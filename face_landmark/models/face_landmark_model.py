import torch
from collections import OrderedDict

from face_landmark.archs import build_network
from face_landmark.losses import build_loss
# from face_landmark.metrics import calculate_metric
from face_landmark.utils import get_root_logger, imwrite, tensor2img
from face_landmark.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel


@MODEL_REGISTRY.register()
class FaceLandmarkModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt):
        super(FaceLandmarkModel, self).__init__(opt)

        # define network
        self.net = build_network(opt['network'])
        self.net = self.model_to_device(self.net)
        self.print_network(self.net)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network', None)
        if load_path is not None:
            param_key = self.opt['path'].get('param_key', 'params')
            self.load_network(self.net, load_path, self.opt['path'].get('strict_load', True), param_key)

        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net with Exponential Moving Average (EMA)
            # net_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_ema = build_network(self.opt['network']).to(self.device)
            # load pretrained model
            load_path = self.opt['path'].get('pretrain_network', None)
            if load_path is not None:
                self.load_network(self.net_ema, load_path, self.opt['path'].get('strict_load', True), 'params_ema')
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_ema.eval()

        # define losses
        if train_opt.get('landmark_opt'):
            self.cri_landmark = build_loss(train_opt['landmark_opt']).to(self.device)
        else:
            self.cri_landmark = None
        if train_opt.get('pose_opt'):
            self.cri_pose = build_loss(train_opt['pose_opt']).to(self.device)
        else:
            self.cri_pose = None
        if train_opt.get('visibility_opt'):
            self.cri_visibility = build_loss(train_opt['visibility_opt']).to(self.device)
        else:
            self.cri_visibility = None
        if train_opt.get('confidence_opt'):
            self.cri_confidence = build_loss(train_opt['confidence_opt']).to(self.device)
        else:
            self.cri_confidence = None
        if train_opt.get('gender_opt'):
            self.cri_gender = build_loss(train_opt['gender_opt']).to(self.device)
        else:
            self.cri_gender = None
        if train_opt.get('expression_opt'):
            self.cri_expression = build_loss(train_opt['expression_opt']).to(self.device)
        else:
            self.cri_expression = None

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

        optim_type = train_opt['optim'].pop('type')
        self.optimizer = self.get_optimizer(optim_type, optim_params, **train_opt['optim'])
        self.optimizers.append(self.optimizer)

    def feed_data(self, data):
        self.img = data.pop('img').to(self.device)
        for name, input_tensor in data.items():
            if torch.is_tensor(input_tensor):
                setattr(self, name, input_tensor.to(self.device))

    def optimize_parameters(self, current_iter):
        self.optimizer.zero_grad()
        self.output_landmarks, self.output_pose, self.output_visibility, self.output_confidence, self.output_gender, self.output_expression = self.net(self.img)

        l_total = 0
        loss_dict = OrderedDict()
        # landmark loss
        if self.cri_landmark:
            l_landmark = self.cri_landmark(self.output_landmarks, self.landmarks, self.weight)
            l_total += l_landmark
            loss_dict['l_landmark'] = l_landmark
        # pose loss
        if self.cri_pose:
            l_pose = self.cri_pose(self.output_pose, self.pose)
            l_total += l_pose
            loss_dict['l_pose'] = l_pose
        # visibility loss
        if self.cri_visibility:
            l_visibility = self.cri_visibility(self.output_visibility, self.visibility)
            l_total += l_visibility
            loss_dict['l_visibility'] = l_visibility
        # confidence loss
        if self.cri_confidence:
            l_confidence = self.cri_confidence(self.output_confidence, self.confidence)
            l_total += l_confidence
            loss_dict['l_confidence'] = l_confidence
        if self.cri_gender:
            l_gender = self.cri_gender(self.output_gender, self.gender)
            l_total += l_gender
            loss_dict['l_gender'] = l_gender
        if self.cri_expression:
            l_expression = self.cri_expression(self.output_expression, self.expression)
            l_total += l_expression
            loss_dict['l_expression'] = l_expression

        l_total.backward()
        self.optimizer.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        if hasattr(self, 'net_ema'):
            self.net_ema.eval()
            with torch.no_grad():
                self.output = self.net_ema(self.img)
        else:
            self.net.eval()
            with torch.no_grad():
                self.output = self.net(self.img)
            self.net.train()

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_ema'):
            self.save_network([self.net, self.net_ema], 'net', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net, 'net', current_iter)
        self.save_training_state(epoch, current_iter)
