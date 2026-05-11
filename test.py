import argparse
import os
from datetime import datetime

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import datasets
import models
import utils
from torchvision.utils import save_image
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.transforms.functional import gaussian_blur


def tensor2PIL(tensor):
    toPIL = T.ToPILImage()
    return toPIL(tensor)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def eval_psnr(loader, model, data_norm=None, eval_type=None, eval_bsize=None,
              verbose=False, save_path=None):
    model.eval()
    
    data_norm = {
        'inp': {'sub': [0.485, 0.456, 0.406], 'div': [0.229, 0.224, 0.225]},
        'gt': {'sub': [0], 'div': [1]}
    }

    if eval_type == 'seg':
        metric_fn = utils.calc_seg
        metric1, metric2 = 'dice', 'iou'

    metric_names = [metric1, metric2]

    val_metric1 = utils.Averager()
    val_metric2 = utils.Averager()

    pbar = tqdm(loader, leave=False, desc='val')

    if save_path is not None:
        path_pred = os.path.join(save_path, 'pred')
        os.makedirs(path_pred, exist_ok=True)

    per_image_metrics = []

    for batch in pbar:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.cuda()

        inp = batch['inp']
        gt = batch['gt']

        with torch.no_grad():
            pred_logits = model.infer(inp)
            pred_prob = torch.sigmoid(pred_logits)

        result1, result2 = metric_fn(pred_prob, gt)
        val_metric1.add(result1.item(), inp.shape[0])
        val_metric2.add(result2.item(), inp.shape[0])


        batch_size = inp.shape[0]
        for i in range(batch_size):
            if 'name' in batch:
                img_name = batch['name'][i]
            else:
                img_name = f"unknown_{len(per_image_metrics)}"
            per_image_metrics.append({
                'name': img_name,
                metric1: result1.item() if hasattr(result1, 'item') else float(result1),
                metric2: result2.item() if hasattr(result2, 'item') else float(result2),
            })

        if save_path is not None:
            for i in range(batch_size):
                if 'name' in batch:
                    name = batch['name'][i]
                    name = os.path.splitext(name)[0]
                else:
                    name = f"unknown_{len(per_image_metrics) - batch_size + i}"
                
                target_h, target_w = inp.shape[2], inp.shape[3]
                
                if 'shape' in batch:
                     if isinstance(batch['shape'], list):
                         target_h = int(batch['shape'][0][i])
                         target_w = int(batch['shape'][1][i])
                     else:
                         target_h = int(batch['shape'][i][0])
                         target_w = int(batch['shape'][i][1])

                # 1. bicubic
                pred_vis = pred_prob[i:i+1]
                if target_h != pred_vis.shape[2] or target_w != pred_vis.shape[3]:
                    pred_vis = F.interpolate(pred_vis, size=(target_h, target_w),
                                             mode='bicubic', align_corners=False)
                    pred_vis = pred_vis.clamp(0, 1)  

                # 2. Gaussian 
                feat_res = 144  
                upscale = max(target_h, target_w) / feat_res
                ks = int(round(upscale)) * 2 + 1  
                ks = max(3, min(ks, 31))          
                sigma = ks / 3.0
                pred_vis = gaussian_blur(pred_vis, kernel_size=[ks, ks], sigma=[sigma, sigma])
                pred_vis = pred_vis.clamp(0, 1)

                # 3. Threshold binarisation
                pred_vis = (pred_vis > 0.5).float().squeeze(0)

                save_image(pred_vis, os.path.join(path_pred, f"{name}.png"))

        if verbose:
            pbar.set_description('val {} {:.4f}'.format(metric1, val_metric1.item()))

    return (val_metric1.item(), val_metric2.item(),
            per_image_metrics, metric_names)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default="configs/cod-sam-vit-l.yaml", help="Configuration file path")
    parser.add_argument('--model', default="save/codown_seg_segformer_dice_20260304_190925/model_epoch_best.pth", help="Trained .pth model path")
    parser.add_argument('--save_path', default="results/codown_seg_segformer_dice3", help="If not empty, save the predicted images to this folder")
    parser.add_argument('--prompt', default='none')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    spec = config['test_dataset']
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    loader = DataLoader(dataset, batch_size=spec['batch_size'],
                        num_workers=8, shuffle=False)

    model = models.make(config['model']).cuda()
    
    print(f"Loading checkpoint from {args.model}...")
    checkpoint = torch.load(args.model, map_location='cuda:0')
    
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=True)
    print("Model loaded successfully.")

    avg1, avg2, per_image_metrics, metric_names = eval_psnr(
        loader, model,
        data_norm=config.get('data_norm'),
        eval_type=config.get('eval_type'),
        eval_bsize=config.get('eval_bsize'),
        verbose=True,
        save_path=args.save_path)

    m1, m2 = metric_names

    os.makedirs(args.save_path, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    metrics_file = os.path.join(args.save_path, f'metrics_{ts}.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Eval type: {config.get('eval_type')}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total images: {len(per_image_metrics)}\n")
        f.write('=' * 80 + '\n\n')

        f.write(f"{'Name':<40} {m1:>10} {m2:>10}\n")
        f.write('-' * 80 + '\n')

        for item in per_image_metrics:
            f.write(f"{item['name']:<40} "
                    f"{item[m1]:>10.4f} "
                    f"{item[m2]:>10.4f}\n")

        f.write('-' * 80 + '\n')
        f.write(f"{'AVERAGE':<40} {avg1:>10.4f} {avg2:>10.4f}\n")

    print(f'\nMetrics saved to: {metrics_file}')

    print('################ Results ################')
    print(f'{m1}: {avg1:.4f}')
    print(f'{m2}: {avg2:.4f}')
    print('#########################################')
