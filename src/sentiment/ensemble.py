def combine(p_lr, p_cnn, w_lr, w_cnn):
    w_total = w_lr + w_cnn
    return (w_lr * p_lr + w_cnn * p_cnn) / w_total
