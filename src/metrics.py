# Quishing project, structural analysis. Metrics use sklearn.metrics.

from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix


def metrics(y, p):
    i = p.notna()
    tn, fp, fn, tp = confusion_matrix(y[i], p[i] >= 0.5, labels=[0, 1]).ravel()
    a = ((y == 0) & ~i).sum()
    b = ((y == 1) & ~i).sum()
    assert tn + fp + fn + tp + a + b == len(y)
    return dict(
        attempts=len(y),
        scored=i.sum(),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        abstain_legit=a,
        abstain_phish=b,
        coverage=i.mean(),
        accuracy_scored=(tn + tp) / i.sum(),
        overall=(tn + tp) / len(y),
        precision=tp / (tp + fp),
        recall_scored=tp / (tp + fn),
        fnr_scored=fn / (tp + fn),
        fpr_scored=fp / (tn + fp),
        f1_scored=2 * tp / (2 * tp + fp + fn),
        roc_auc=roc_auc_score(y[i], p[i]),
        average_precision=average_precision_score(y[i], p[i]),
        recall_all=tp / (tp + fn + b),
        miss_all=(fn + b) / (tp + fn + b),
        fpr_all=fp / (tn + fp + a),
        f1_all=2 * tp / (2 * tp + fp + fn + b),
    )
