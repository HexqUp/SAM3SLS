import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def calculate_metrics(label_dir, pred_dir, out_txt):
    label_files = sorted([f for f in os.listdir(label_dir) if f.endswith('.png')])
    pred_files = sorted([f for f in os.listdir(pred_dir) if f.endswith('.png')])

    assert label_files == pred_files, "The label and the predicted filename do not match"

    max_class = 0
    for f in label_files:
        lbl = np.array(Image.open(os.path.join(label_dir, f)))
        max_class = max(max_class, lbl.max())
    num_classes = int(max_class + 1)

    num_classes = 2
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def img_to_bin(path):
        img = Image.open(path).resize((512, 512), Image.NEAREST)
        arr = np.array(img)
        
        if arr.ndim == 2:
            arr = np.stack([arr]*3, axis=-1)
        elif arr.shape[2] == 4:  # RGBA
            arr = arr[..., :3]
        
        return np.where(np.all(arr == 0, axis=-1), 0, 1)

    for file in tqdm(label_files):
        label_bin = img_to_bin(os.path.join(label_dir, file))
        pred_bin = img_to_bin(os.path.join(pred_dir, file))
        assert label_bin.shape == pred_bin.shape, f"{file} shape mismatch: label {label_bin.shape}, pred {pred_bin.shape}"
        mask = (label_bin >= 0) & (label_bin < 2)
        conf_mat += np.bincount(
            2 * label_bin[mask].astype(int) + pred_bin[mask].astype(int),
            minlength=4
        ).reshape(2, 2)

    TP = np.diag(conf_mat)
    FP = conf_mat.sum(axis=0) - TP
    FN = conf_mat.sum(axis=1) - TP
    TN = conf_mat.sum() - (TP + FP + FN)

    iou = TP / (TP + FP + FN + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    pa = TP / (conf_mat.sum(axis=1) + 1e-10)

    miou = np.nanmean(iou)
    mrecall = np.nanmean(recall)
    mprecision = np.nanmean(precision)
    mpa = np.nanmean(pa)

    with open(out_txt, 'w') as f:
        f.write(f"mIoU: {miou:.4f}\n")
        f.write(f"mRecall: {mrecall:.4f}\n")
        f.write(f"mPrecision: {mprecision:.4f}\n")
        f.write(f"mPA: {mpa:.4f}\n")
        f.write("\nPer-class results:\n")
        for c in range(num_classes):
            f.write(f"Class {c}: IoU={iou[c]:.4f}, Recall={recall[c]:.4f}, Precision={precision[c]:.4f}, PA={pa[c]:.4f}\n")
    print("Results written to:", out_txt)

if __name__ == "__main__":
    label_dir = "img_SLS_labels"  # label
    pred_dir = "results/SLS/img_SLS_segearthov3_out"   # predicted
    out_txt = "results/SLS_metrics/img_SLS_segearthov3_out.txt"  # metrics
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    calculate_metrics(label_dir, pred_dir, out_txt)