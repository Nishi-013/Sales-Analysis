# src/hybrid.py
def hybrid_predict(uucf_model, svd_model, user, item, alpha=0.7):
    """
    alpha = weight for UUCF, (1-alpha) for SVD
    """
    pred_uucf = uucf_model.predict(user, item).est
    pred_svd = svd_model.predict(user, item).est
    return alpha * pred_uucf + (1 - alpha) * pred_svd