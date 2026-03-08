import numpy as np
import torch.nn as nn
from torch import Tensor
import torch
from pydantic import BaseModel
from typing import List, Any
import math

class FCNN(BaseModel):
    input: List[int]
    output: int
    fcnn: Any

class FCNN_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = None, None, None

    def generate_fcnn(self, N_input: int,
                      hidden_ratio: float) -> nn.Module:
        if N_input <= 2:
            self.fc1 = nn.Linear(N_input, N_input, dtype=torch.float64)
            self.fc2 = nn.Linear(N_input, N_input, dtype=torch.float64)
            self.fc3 = nn.Linear(N_input, 1, dtype=torch.float64)

            self.initialize_weights(self.fc1)
            self.initialize_weights(self.fc2)
            self.initialize_weights(self.fc3)

        else:
            N_hidden = math.ceil(N_input*hidden_ratio)
            self.fc1 = nn.Linear(N_input, N_hidden, dtype=torch.float64)
            self.fc2 = nn.Linear(N_hidden, N_hidden, dtype=torch.float64)
            self.fc3 = nn.Linear(N_hidden, 1, dtype=torch.float64)

            self.initialize_weights(self.fc1)
            self.initialize_weights(self.fc2)
            self.initialize_weights(self.fc3)

        def forward(x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x

        return lambda x: forward(x)

    def initialize_weights(self, fc_layer: nn.Linear) -> None:
        fc_layer_shape = list(fc_layer.weight.shape)
        custom_weight = torch.randn(*fc_layer_shape, dtype=torch.float64)
        custom_bias = torch.randn(fc_layer_shape[0], dtype=torch.float64)*5
        with torch.no_grad():
            fc_layer.weight.copy_(custom_weight)
            fc_layer.bias.copy_(custom_bias)

def generate_all_fcnn(adj: np.ndarray,
                      hidden_ratio: float) -> dict[int,FCNN]:
    fcnn_dict = {}
    M = len(adj)
    for output_index in range(M):
        output = output_index
        input = [id for id, edge in enumerate(adj[:,output_index]) if edge == 1]
        if not input:
            print(f"node {output_index} is a root")
            fcnn_dict[output] = FCNN(input=input, output=output, fcnn=None)
        else:
            fcnn_model = FCNN_model()
            fcnn = fcnn_model.generate_fcnn(N_input=len(input), hidden_ratio=hidden_ratio)
            fcnn_dict[output] = FCNN(input=input, output=output, fcnn=fcnn)
    return fcnn_dict

def forward_pass(fcnn_dict: dict[int, FCNN],
                 root_value: dict[int, List[Tensor]]) -> dict[int, List[Tensor]]:
    output_node_value = {}
    for output_node, fcnn in fcnn_dict.items():
        input_nodes = fcnn.input
        if not input_nodes:
            # node is a root
            output_node_value[output_node] = root_value[output_node]
        else:
            # node is not a root
            if len(input_nodes) > 1:
                node_stack = [output_node_value[node].reshape(-1,) for node in input_nodes]
                node_stack_tensor = torch.stack(node_stack, dim=1)
                output_node_value[output_node] = fcnn.fcnn(node_stack_tensor)
            else:
                output_node_value[output_node] = fcnn.fcnn(output_node_value[input_nodes[0]])

    return output_node_value



if __name__ == "__main__":
    from src.dag_generation import generate_DAG, plot_DAG
    import time

    M = 6
    density = 0.7
    #seed = int(str(time.time())[-3:])
    seed = 123
    Adj = generate_DAG(M=M, density=density, seed=seed)
    print(f"adjacency matrix:\n{Adj}")

    #NN = fcnn_generator.generate_fcnn(N_input=3)
    #input_tensor = torch.tensor(np.array([1,2,3]), dtype=torch.float64)
    #print(input_tensor)
    #print(NN(input_tensor))

    hidden_ratio = 1.5
    fcnn_dict = generate_all_fcnn(adj=Adj, hidden_ratio=hidden_ratio)
    print(f"FCNN_dict:\n{fcnn_dict}")

    N = 100
    root_value = {0:torch.randn((N,1), dtype=torch.float64)*5}
    output_node_value = forward_pass(fcnn_dict=fcnn_dict,
                                     root_value=root_value)
    output_node_value = {node: value.detach().numpy().reshape(-1,) for node, value in output_node_value.items()}
    print(f"output node value:\n{output_node_value}")
