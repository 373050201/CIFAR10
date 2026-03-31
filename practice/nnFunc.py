import torch
import torch.nn.functional as f



input=torch.tensor([[1,2,0,3,1],
                    [0,1,2,3,1],
                    [1,2,1,0,0],
                    [5,2,3,1,1],
                    [2,1,0,1,1]])

kernel=torch.tensor([[1,2,1],
                     [0,1,0],
                     [2,1,0]])

input=torch.reshape(input,(1,1,5,5))
kernel=torch.reshape(kernel,(1,1,3,3))

#conv2d
output1_conv2d=f.conv2d(input,kernel)
output2_conv2d=f.conv2d(input,kernel,stride=2)
print(output1_conv2d)
print(output2_conv2d)

#maxPool2d
output_maxPool2d=f.max_pool2d(input,2)
print(output_maxPool2d)