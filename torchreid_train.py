from torchreid.reid.data import ImageDataManager
from torchreid.reid.engine import ImageSoftmaxEngine
from torchreid.reid.models import build_model
from torchreid.reid.optim import build_optimizer, build_lr_scheduler

def main():
    datamanager = ImageDataManager(
        root='data',
        sources='market1501',
        height=256,
        width=128,
        batch_size_train=64,
        batch_size_test=128,
        transforms=['random_flip','random_crop','random_erase']
    )

    model = build_model(
        name='resnet50',
        num_classes=datamanager.num_train_pids,
        loss='softmax',
        pretrained=True
    )

    optimizer = build_optimizer(model, optim='adam', lr=0.00035)
    scheduler = build_lr_scheduler(optimizer, lr_scheduler='single_step', stepsize=20)

    engine = ImageSoftmaxEngine(datamanager, model, optimizer, scheduler)
    engine.run(save_dir='log/resnet50', max_epoch=60, eval_freq=5)

if __name__ == "__main__":
    main()
