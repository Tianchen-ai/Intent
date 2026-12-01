"""Synchronous CPU submission on the caller's thread and affinity set."""


def submit(enqueue, device):
    enqueue()
    return (lambda: None), (lambda: True)
