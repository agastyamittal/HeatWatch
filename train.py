import config
import os
import torch
import torch.optim as optim
from model import Yolov3
from tqdm import tqdm
from utils import mean_average_precision
from utils import get_evaluation_bboxes
from utils import save_checkpoint
from utils import load_checkpoint
from utils import find_checkpoint
from utils import assert_drive_mounted
from utils import check_class_accuracy
from utils import get_loaders
from utils import drive_backup
from utils import log_epoch
from loss import YoloLoss
torch.backends.cudnn.benchmark = True

def train_function(train_loader, model, optimizer, loss_function, scaler, scaled_anchors):
    loop = tqdm(train_loader, leave=True)
    losses=[]
    mean_loss = 0.0
    for batchIndex, (x,y) in enumerate(loop):
        x = x.to(config.DEVICE)
        y0, y1, y2 = (y[0].to(config.DEVICE), y[1].to(config.DEVICE), y[2].to(config.DEVICE))
        with torch.amp.autocast(device_type=config.DEVICE):
            out = model(x)
            loss = (loss_function(out[0], y0, scaled_anchors[0])+loss_function(out[1], y1, scaled_anchors[1])+loss_function(out[2], y2, scaled_anchors[2]))
        losses.append(loss.item())
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        mean_loss = sum(losses) / len(losses)
        loop.set_postfix(loss=mean_loss)
    return mean_loss

def main():
    model = Yolov3(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    loss_function = YoloLoss()
    scaler = torch.amp.GradScaler()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,)
    train_loader, test_loader, train_eval_loader = get_loaders(train_csv_path=config.DATASET+config.TRAIN_CSV, test_csv_path=config.DATASET+config.TEST_CSV)

    os.makedirs(config.CKPT_DIR, exist_ok=True)
    log_path = os.path.join(config.DRIVE_CKPT_DIR or config.CKPT_DIR, "train_log_real.csv")
    assert_drive_mounted(log_path)

    start_epoch = 0
    if config.LOAD_MODEL:
        resume_from, checkpoint = find_checkpoint([config.CHECKPOINT_FILE, config.DRIVE_CHECKPOINT_FILE, config.DRIVE_CHECKPOINT_PREV,])
        if resume_from is None:
            raise SystemExit(
                "LOAD_MODEL=True but no readable checkpoint was found in any of:\n"
                f"  {config.CHECKPOINT_FILE}\n"
                f"  {config.DRIVE_CHECKPOINT_FILE}\n"
                f"  {config.DRIVE_CHECKPOINT_PREV}\n"
                "Refusing to train from scratch, because epoch 0 would overwrite "
                "the Drive backup. Set LOAD_MODEL=False to start a genuinely new run.")
        start_epoch = load_checkpoint(resume_from, model, optimizer, config.LEARNING_RATE, scaler, checkpoint=checkpoint,)

    scaled_anchors = (torch.tensor(config.ANCHORS) * torch.tensor(config.S).unsqueeze(1).unsqueeze(2).repeat(1,3,2)).to(config.DEVICE)

    def write_checkpoint(epoch, force_drive=False):
        if not config.SAVE_MODEL:
            return
        save_checkpoint(model, optimizer, scaler, epoch, filename=config.CHECKPOINT_FILE)
        if force_drive or epoch % config.DRIVE_SAVE_EVERY == 0:
            drive_backup(config.CHECKPOINT_FILE, config.DRIVE_CKPT_DIR)

    epoch = start_epoch
    try:
        for epoch in range(start_epoch, config.NUM_EPOCHS):
            print(f"=== Epoch {epoch}/{config.NUM_EPOCHS - 1} ===")
            mean_loss = train_function(train_loader, model, optimizer, loss_function, scaler, scaled_anchors)
            write_checkpoint(epoch)

            mapval = ""
            if epoch > 0 and epoch % config.EVAL_EVERY == 0:
                check_class_accuracy(model, test_loader, threshold=config.CONF_THRESHOLD)
                pred_boxes, true_boxes = get_evaluation_bboxes(
                    test_loader,
                    model,
                    iou_threshold=config.NMS_IOU_THRESH,
                    anchors=config.ANCHORS,
                    threshold=config.CONF_THRESHOLD,
                    max_batches=config.EVAL_MAX_BATCHES,)
                mapval = mean_average_precision(
                    pred_boxes,
                    true_boxes,
                    iou_threshold=config.MAP_IOU_THRESH,
                    box_format="midpoint",
                    num_classes=config.NUM_CLASSES,).item()
                print(f"MAP: {mapval}")
                model.train()

            log_epoch(log_path, epoch, mean_loss, mapval)
    except KeyboardInterrupt:
        print("\nInterrupted -- saving checkpoint before exit")
        write_checkpoint(epoch, force_drive=True)

if __name__ == "__main__":
    main()
