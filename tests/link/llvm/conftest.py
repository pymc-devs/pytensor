import os


# Every program compiled by these tests checks that its calls release all the memory
# they take (`Options.check_memory`).
os.environ.setdefault("PYTENSOR_LLVM_CHECK_MEMORY", "1")
