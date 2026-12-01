"""Submission and result semantics shared by installed runtime modules."""


def submit_device(enqueue, device):
    import torch

    api = getattr(torch, device.type)
    with api.device(device):
        stream = api.current_stream(device)
        capturing = getattr(api, "is_current_stream_capturing", lambda: False)()
        enqueue()
        event = (
            api.Event(external=True)
            if capturing and device.type == "cuda"
            else api.Event()
        )
        event.record(stream)

    return event.synchronize, event.query


class PreparedLaunch:
    previous = None

    @property
    def receipt(self):
        return getattr(getattr(self, "artifact", None), "receipt", None)

    def launch(self):
        wait, poll = self.submit(self.enqueue, self.device)
        return self.completion_type(wait, poll, self)

    def wait_previous(self):
        previous = self.previous
        if previous is not None:
            previous.wait()
            if previous is self.previous:
                self.previous = None

    def execute(self):
        """Ordinary call semantics: accelerator enqueues on current stream; CPU returns after native completion."""
        self.wait_previous()
        self.enqueue()
