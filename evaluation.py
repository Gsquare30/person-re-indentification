from torchreid.reid.data import ImageDataManager
from torchreid.reid.engine import ImageSoftmaxEngine
from torchreid.reid.models import build_model
from torchreid.reid.utils import load_pretrained_weights
from torchreid.reid.metrics.rank import evaluate_rank
import matplotlib.pyplot as plt

def main():
    datamanager = ImageDataManager(root='data', sources='market1501')

    model = build_model(name='resnet50',
                        num_classes=datamanager.num_train_pids,
                        loss='softmax')

    load_pretrained_weights(model, 'log/resnet50/model/model.pth.tar')

    engine = ImageSoftmaxEngine(datamanager, model)

    # 🔹 Get distance matrix + labels
    distmat, q_pids, g_pids, q_camids, g_camids = engine._evaluate()

    # 🔹 Compute CMC & mAP
    cmc, mAP = evaluate_rank(distmat, q_pids, g_pids, q_camids, g_camids)

    print("Rank-1 :", cmc[0])
    print("Rank-5 :", cmc[4])
    print("Rank-10:", cmc[9])
    print("mAP    :", mAP)

    # 🔹 Plot CMC Curve
    plt.plot(cmc[:20])
    plt.title("CMC Curve")
    plt.xlabel("Rank")
    plt.ylabel("Matching Accuracy")
    plt.savefig("cmc_curve.png")
    plt.close()
    print("Saved cmc_curve.png")

if __name__ == "__main__":
    main()
