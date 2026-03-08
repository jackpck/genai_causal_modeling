# Causal Modeling

## Step 1 - DAG generation

- Generate adjacency matrix for DAG, which must be an upper triangle matrix when topologically sorted
    
## Step 2 - Causal relationship generation

- Identify root nodes with no parents. Generate random value for each root node independently
- For each non-root node, build a FCNN with input = parents of the node
- Weight matrices can be generated such that the spectral density is power-law, as stipulated by 
Heavy-Trailed Self-Regularization (HTSR) theory that it corresponds to a well trained NN that extracted
subtle correlations  
