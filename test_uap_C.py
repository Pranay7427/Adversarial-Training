from __future__ import division

import os, sys, time, random, copy
import numpy as np
import torch
import argparse
import torch.backends.cudnn as cudnn
import torch.nn as nn
from collections import OrderedDict

from utils.data import get_data_specs, get_data, get_cifar10c_gaussian_noise_loader, Normalizer
from utils.utils import *
from utils.network import *
from utils.training import *


def parse_arguments():
    parser = argparse.ArgumentParser(description='Evaluate CIFAR-10-C Gaussian Noise Robustness')
    parser.add_argument('--pretrained_dataset', default='cifar10', choices=['cifar10'], help='Pretrained dataset')
    parser.add_argument('--test_arch', default='resnet50', choices=['resnet50', 'wideresnet', 'resnet110'], help='Model architecture')
    parser.add_argument('--model_name', type=str, default='model.pth', help='Model filename')
    parser.add_argument('--pretrained_seed', type=int, default=123, help='Random seed')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--ngpu', type=int, default=1, help='Number of GPUs')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--severity', type=int, default=5, choices=[1, 2, 3, 4, 5], help='Severity level for Gaussian noise')
    parser.add_argument('--gaussian_root', type=str, required=True, help='Root path of CIFAR-10-C corruption folder')
    parser.add_argument('--result_subfolder', type=str, default='gaussian_eval', help='Where to save results')
    parser.add_argument('--postfix', type=str, default='', help='Postfix for result folder')
    args = parser.parse_args()

    args.use_cuda = args.ngpu > 0 and torch.cuda.is_available()

    if args.pretrained_seed is None:
        args.pretrained_seed = random.randint(1, 10000)
    return args


def main():
    args = parse_arguments()

    random.seed(args.pretrained_seed)
    torch.manual_seed(args.pretrained_seed)
    if args.use_cuda:
        torch.cuda.manual_seed_all(args.pretrained_seed)
    cudnn.benchmark = True

    result_path = get_result_path(
        dataset_name='cifar10c-gaussian',
        network_arch=args.test_arch,
        random_seed=args.pretrained_seed,
        result_subfolder=args.result_subfolder,
        postfix=args.postfix)

    log_file_name = os.path.join(result_path, 'log.txt')
    print("Log file: {}".format(log_file_name))
    log = open(log_file_name, 'w')
    print_log('save path : {}'.format(result_path), log)
    state = {k: v for k, v in args._get_kwargs()}
    for key, value in state.items():
        print_log("{} : {}".format(key, value), log)

    num_classes, (mean, std), input_size, num_channels = get_data_specs('cifar10')

    test_loader = get_cifar10c_gaussian_noise_loader(
        corruption_root=args.gaussian_root,
        severity=args.severity,
        batch_size=args.batch_size,
        num_workers=args.workers)

    print_log("=> Creating model '{}'".format(args.test_arch), log)

    model_path = get_model_path(
        dataset_name='cifar10',
        network_arch=args.test_arch,
        random_seed=args.pretrained_seed)
    model_weights_path = os.path.join(model_path, args.model_name)

    model = get_network(
        args.test_arch,
        input_size=input_size,
        num_classes=num_classes,
        finetune=False)

    model.eval()

    if 'repaired' in args.model_name:
        model = torch.load(model_weights_path, map_location=torch.device('cpu'),weights_only=False)
    else:
        if args.test_arch == 'resnet110':
            sd0 = torch.load(model_weights_path)['state_dict']
            model.load_state_dict(sd0, strict=True)
        else:
            model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cpu')))

    model = torch.nn.DataParallel(model, device_ids=list(range(args.ngpu)))

    if args.test_arch == 'resnet110':
        normalize = Normalizer(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        model = nn.Sequential(normalize, model)

    total_params = get_num_parameters(model)
    print_log("Target Network Total # parameters: {}".format(total_params), log)

    if args.use_cuda:
        model = model.cuda()

    print_log("Evaluating on CIFAR-10-C Shot Noise (severity: {})".format(args.severity), log)

    metrics_evaluate_test(
        data_loader=test_loader,
        target_model=model,
        uap=None,
        mask=None,
        log=log,
        use_cuda=args.use_cuda)

    log.close()


if __name__ == '__main__':
    main()
