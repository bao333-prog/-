"""保持与训练/评分一致的FP32设置，然后调用随包预测入口。"""
import torch
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
from predict_impl import *
if __name__=="__main__":
    main()
