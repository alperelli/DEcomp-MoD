def adjust_learning_rate(optimizer, step, lr):

    if step % 500 == 0:
        lr = lr * 0.98
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    return lr

