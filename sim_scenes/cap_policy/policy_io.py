"""Length-framed local IPC between the sim environment and the PyTorch container."""
import io
import struct
import numpy as np

def send(stream,**arrays):
    body=io.BytesIO();np.savez(body,**arrays);packet=body.getvalue()
    stream.write(struct.pack('!I',len(packet)));stream.write(packet);stream.flush()

def receive(stream):
    header=stream.read(4)
    if not header:return None
    n=struct.unpack('!I',header)[0]
    if n>32*1024**2:raise ValueError('Oversized inference packet')
    data=stream.read(n)
    if len(data)!=n:raise EOFError('Truncated inference packet')
    with np.load(io.BytesIO(data),allow_pickle=False) as z:return {k:z[k] for k in z.files}
