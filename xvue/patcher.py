from pathlib import Path


def patch(old, new):
    global code
    if code.count(old) != 1:
        raise RuntimeError("Unexpected base trainer: " + old)
    code = code.replace(old, new)


def trainfile(path):
    global code
    code = path.read_text()
    patch("import math", "import math\nimport time")
    patch("return 0., 0.", "return 0., 0., 0., 0.")
    patch(
        "return ap, ap50",
        """# Macro precision and recall at the best F1 point on the COCO IoU=.50 curve.
    precision = ev.eval["precision"][0, :, :, 0, -1]
    precision = np.maximum(precision, 0).sum(1) / np.maximum((precision >= 0).sum(1), 1)
    recall = np.linspace(0., 1., len(precision))
    ix = int(np.argmax(2 * precision * recall / np.maximum(precision + recall, 1e-10)))
    return ap, ap50, float(precision[ix]), float(recall[ix])""",
    )
    patch(
        "        for j, (images, labels)",
        """        started = time.monotonic()
        loss_total = torch.zeros((), device=device)
        for j, (images, labels)""",
    )
    patch(
        "            loss.backward()",
        """            loss_total += loss.detach()
            loss.backward()""",
    )
    patch(
        "        if rank == 0:\n            # Swap",
        """        if world > 1:
            dist.all_reduce(loss_total)
        if rank == 0:
            # Swap""",
    )
    patch("ap, ap50 = validate", "ap, ap50, val_p, val_r = validate")
    patch(
        "row = dict(epoch=epoch+1,",
        """row = dict(elapsed=time.monotonic()-started, train_loss=loss_total.item()/(world*len(tr)),
                       precision=val_p, recall=val_r, epoch=epoch+1,""",
    )
    compile(code, str(path), "exec")
    path.write_text(code)


if __name__ == "__main__":
    import sys

    trainfile(Path(sys.argv[1]))
