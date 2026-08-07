import argparse, os, sys
import cv2, numpy as np, torch
from PIL import Image
sys.path.append('/root/lanyun-tmp')
from gradcam_common import overlay_cam_on_rgb, ensure_dir
from ultralytics.nn.tasks import load_checkpoint


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--img',required=True); ap.add_argument('--out',required=True); ap.add_argument('--imgsz',type=int,default=640); args=ap.parse_args()
    m,_ = load_checkpoint(args.ckpt, device='cpu')
    m.eval()
    target=None
    for mod in m.modules():
        if isinstance(mod, torch.nn.Conv2d): target=mod
    c={}
    h=target.register_forward_hook(lambda mm,i,o: c.update({'acts':o}))
    rgb=np.array(Image.open(args.img).convert('RGB'))
    im=cv2.resize(rgb,(args.imgsz,args.imgsz),interpolation=cv2.INTER_LINEAR)
    x=torch.from_numpy(im).permute(2,0,1).float().unsqueeze(0)/255.0
    _=m(x)
    acts=c['acts'][0].detach().cpu().numpy()
    cam=np.maximum(acts.mean(axis=0),0)
    cam=cv2.resize(cam,(rgb.shape[1],rgb.shape[0]))
    over=overlay_cam_on_rgb(rgb,cam)
    ensure_dir(os.path.dirname(args.out)); Image.fromarray(over).save(args.out)
    h.remove(); print(args.out)

if __name__=='__main__': main()
