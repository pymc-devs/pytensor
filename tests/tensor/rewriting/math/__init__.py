from pytensor.configdefaults import config


def _elemwise_int_dtype(x):
    return "int8" if config.cast_policy == "custom" else x.dtype
