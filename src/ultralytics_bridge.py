"""Isolate the Python-only Ultralytics .pt API from the editor process."""
import json
import os
import sys

reply = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)
os.dup2(2, 1)  # library logs and download progress must not enter the protocol


def send(value):
    print(json.dumps(value, allow_nan=False), file=reply)


try:
    import numpy as np
    import torch
    from ultralytics import SAM, YOLO
except Exception as error:
    send({'error': 'Установите Ultralytics и PyTorch: ' + str(error)})
    sys.exit(1)

send('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
stream = sys.stdin.buffer
model = None
for line in stream:
    try:
        args = json.loads(line)
        op = args.pop('op')
        if op == 'load':
            model = (SAM if args['sam'] else YOLO)(args['model'])
            send(None if args['sam'] else dict(model.names) if isinstance(model.names, dict) else dict(enumerate(model.names)))
            continue
        frames = []
        for w, h in args.pop('sizes'):
            rgb = np.frombuffer(stream.read(w*h*3), np.uint8).reshape(h, w, 3)
            frames.append(rgb[:, :, ::-1].copy())
        results = model.predict(frames[0] if op == 'mask' else frames, verbose=False, **args)
        if op == 'mask':
            masks = results[0].masks
            if masks is None or not len(masks):
                send(None)
            else:
                import cv2
                mask = (masks.data[0].cpu().numpy() > 0.5).astype('uint8')
                _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
                x, y, r, b = args['bboxes'][0]
                overlap = np.bincount(ids[int(y):int(np.ceil(b)), int(x):int(np.ceil(r))].ravel(), minlength=len(stats))
                send(np.column_stack((stats, overlap))[1:].tolist())
        else:
            send([r.boxes.data.detach().cpu().tolist() if r.boxes is not None else [] for r in results])
    except Exception as error:
        send({'error': str(error)})
