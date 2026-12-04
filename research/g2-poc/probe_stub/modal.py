"""A stand-in for the `modal` package, for the local probe only: every attribute and call returns another stand-in,
and a stand-in called on one function (a decorator) returns that function. It lets the driver's module-level code
run at the path Modal puts it (/root/g2_poc.py) in a container without Modal."""


class _Any:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return _Any()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return _Any()


def __getattr__(name):
    return _Any()
