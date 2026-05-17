import torch.nn as nn
import torch
import torch.nn.functional as F


class Decoder(nn.Module):
    def __init__(
        self,
        dims,
        dropout=None,
        dropout_prob=0.1,
        norm_layers=(),
        latent_in=(),
        weight_norm=True,
        use_tanh=True
    ):
        super(Decoder, self).__init__()

        ##########################################################
        # <================START MODIFYING CODE<================>
        ##########################################################
        # Define the network architecture
        self.dims = dims
        self.latent_in = latent_in # [4] means skip connection after layer 4
        
        self.layers = nn.ModuleList()
        
        current_in_dim = 3
        for i in range(len(dims)):
            out_dim = dims[i]
            
            # If the NEXT layer is a skip connection, this layer must output 509
            if i + 1 in self.latent_in:
                out_dim = dims[i] - 3
            
            layer = nn.Linear(current_in_dim, out_dim)
            if weight_norm:
                layer = nn.utils.weight_norm(layer)
            self.layers.append(layer)
            
            # The input dim for the next layer is this layer's output
            current_in_dim = out_dim
            # ... unless the next layer is a skip connection, then we add 3
            if i + 1 in self.latent_in:
                current_in_dim += 3

        self.last_fc = nn.Linear(dims[-1], 1)
        if weight_norm:
            self.last_fc = nn.utils.weight_norm(self.last_fc)
            
        self.dropout_prob = dropout_prob
        self.dropout = nn.Dropout(dropout_prob)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01) # common learnable slope usually implies default or specific param
        self.tanh = nn.Tanh()
    
    # input: N x 3
    def forward(self, input):
        x = input
        
        for i, layer in enumerate(self.layers):
            if i in self.latent_in:
                # Concatenate with original input
                x = torch.cat([x, input], dim=-1)
            
            x = layer(x)
            
            # Apply activation, dropout (except potentially the very last hidden layer before last_fc)
            x = self.leaky_relu(x)
            x = self.dropout(x)

        x = self.last_fc(x)
        x = self.tanh(x)

        return x
