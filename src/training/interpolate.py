import torch


def no_interpolate(tokenized_texts, encode_text_fn):
    """
    select first of the texts and encode it
    """
    # randomly select one of the texts
    idx = 1
    # encode the text
    features = encode_text_fn(tokenized_texts[idx], normalize=True)
    return features


def global_interpolate(tokenized_texts, encode_text_fn):
    """
    tokenized_texts: [(b,seq_len), (b,seq_len), ...]
    first, encode the texts
    features: [(b,dim), (b,dim), ...]
    """
    features = [encode_text_fn(text, normalize=True) for text in tokenized_texts]
    """
    return: (b,dim) is the average of the features.
    """
    features = torch.stack(features, dim=0)
    features = torch.mean(features, dim=0)
    return features


def global_interpolate_weighted(tokenized_texts, encode_text_fn, weights):
    """
    tokenized_texts: [(b,seq_len), (b,seq_len), ...]
    first, encode the texts
    features: [(b,dim), (b,dim), ...]
    weights: (b, n_tokenized_texts)
    """
    features = [encode_text_fn(text, normalize=True) for text in tokenized_texts]
    """
    return: (b,dim) is the average of the features.
    """
    # # see if there is any NaN in the weights, features, if so, print the shapes and exit
    if torch.isnan(weights).any() or torch.isinf(weights).any():
        print("NaN in weights")
        print(f"shape of weights: {weights.shape}")
        print(f"shape of features: {len(features)}, {features[0].shape}")
        exit(0)
    # print(f"shape of weights: {weights.shape}")
    # print(f"shape of features: {len(features)}, {features[0].shape}")
    # print("sum of weights:", weights.sum(dim=1))
    # exit(0)
    features = torch.stack(features, dim=0) # shape: (n_tokenized_texts, b, dim)
    if torch.isnan(features).any() or torch.isinf(features).any():
        print("NaN in features 00")
        print(f"shape of features: {features.shape}")
        print(f"shape of weights: {weights.shape}")
        for i in range(len(tokenized_texts)):
            print(f"text {i}: {tokenized_texts[i]}, contains na or inf: {torch.isnan(tokenized_texts[i]).any() or torch.isinf(tokenized_texts[i]).any()}")
            print(f"features {i}: {features[i]}, contains na or inf: {torch.isnan(features[i]).any() or torch.isinf(features[i]).any()}")
            print(f"weights {i}: {weights[i]}, contains na or inf: {torch.isnan(weights[i]).any() or torch.isinf(weights[i]).any()}")
        print("sum of weights:", weights.sum(dim=1))
        print("features:", features, "contains na or inf:", torch.isnan(features).any() or torch.isinf(features).any())
        print("weights:", weights, "contains na or inf:", torch.isnan(weights).any() or torch.isinf(weights).any())
        exit(0)
    # features = torch.einsum('ijk,ji->ijk', features, weights) # shape: (n_tokenized_texts, b, dim)
    features = features.unsqueeze(-1) * weights.t().unsqueeze(-1).unsqueeze(-1)  # shape: (n_tokenized_texts, b, dim, 1)
    features = features.sum(dim=0).squeeze(-1)  # shape: (b, dim)
    # # # this wont generate gradients, so we use a different method:
    # weights = weights.unsqueeze(-1)  # shape: (b, n_tokenized_texts, 1)
    # features = features * weights  # shape: (n_tokenized_texts, b, dim)
    # features = features.sum(dim=0)  # shape: (b, dim)
    # see if there is any NaN in the features, if so, print the shapes and exit
    if torch.isnan(features).any() or torch.isinf(features).any():
        print("NaN in features 01")
        print(f"shape of features: {features.shape}")
        print(f"shape of weights: {weights.shape}")
        # print the features, the texts, and the weights
        for i in range(len(tokenized_texts)):
            print(f"text {i}: {tokenized_texts[i]}, contains na or inf: {torch.isnan(tokenized_texts[i]).any() or torch.isinf(tokenized_texts[i]).any()}")
            print(f"features {i}: {features[i]}, contains na or inf: {torch.isnan(features[i]).any() or torch.isinf(features[i]).any()}")
            print(f"weights {i}: {weights[i]}, contains na or inf: {torch.isnan(weights[i]).any() or torch.isinf(weights[i]).any()}")
        print("sum of weights:", weights.sum(dim=1))
        print("features:", features, "contains na or inf:", torch.isnan(features).any() or torch.isinf(features).any())
        exit(0)
    # features = features.sum(dim=0)  # shape: (b, dim)
    # # normalize the features
    # eps = 1e-8
    # features = features / (features.norm(dim=1, keepdim=True) + eps)
    # see if there is any NaN in the features, if so, print the shapes and exit
    if torch.isnan(features).any() or torch.isinf(features).any():
        print("NaN in features 02")
        print(f"shape of features: {features.shape}")
        print(f"shape of weights: {weights.shape}")
        exit(0)
    return features


def local_interpolate(tokenized_texts, encode_text_fn, padding_token=0):
    """
    untested, do not use
    tokenized_texts: [(b,context_length), (b,context_length), ...]
    first, concatenate the tokenized texts from the same id
    """
    raise NotImplementedError("local_interpolate is not tested yet, please dont use it.")
    context_length = tokenized_texts[0].shape[1]
    # concatenate along token dimension: shape (batch_size, num_texts * context_length)
    tokens_cat = torch.cat(tokenized_texts, dim=1)
    device = tokens_cat.device
    B, T = tokens_cat.shape
    mask = tokens_cat != padding_token  # (B, T)
    valid_counts = mask.sum(dim=1)  # (B,)
    # initialize output with padding tokens
    out = tokens_cat.new_full((B, context_length), padding_token)

    # Process rows where valid tokens exceed context_length
    oversize = (valid_counts > context_length).nonzero(as_tuple=True)[0]
    if oversize.numel() > 0:
        # For oversize rows, assign a random number to each token; padded tokens get high values
        rand_vals = torch.rand(len(oversize), T, device=device)
        rand_vals.masked_fill_(~mask[oversize], 1e9)
        # choose the context_length tokens with smallest random values
        sel_idx = torch.topk(rand_vals, k=context_length, largest=False).indices  # (n, context_length)
        # sort indices to preserve the original order
        sel_idx, _ = torch.sort(sel_idx, dim=1)
        out[oversize] = torch.gather(tokens_cat[oversize], 1, sel_idx)

    # Process rows where valid tokens are less than or equal to context_length
    undersize = (valid_counts <= context_length).nonzero(as_tuple=True)[0]
    if undersize.numel() > 0:
        # For each undersize row, simply gather the valid tokens (already in original order)
        # and let the remaining positions remain as padding.
        for idx in undersize.tolist():
            valid_idx = torch.nonzero(mask[idx], as_tuple=False).squeeze(1)
            out[idx, :valid_idx.numel()] = tokens_cat[idx, valid_idx]

    features = encode_text_fn(out, normalize=True)
    # features: (b, dim)
    return features
   

class NORInterpolator:
    def __init__(self, rom_chkp_path, input_dim=512, assist_dim=1536, n=5,
                 n_encode_layers=6, n_cross_attn_layers=2):
        from .rom.regression_offset_model import RegressionOffsetModel
        self.rom = RegressionOffsetModel(input_dim, assist_dim, n, 
                                         n_encode_layers=n_encode_layers,
                                         n_cross_attn_layers=n_cross_attn_layers)
        self.rom.load_state_dict(torch.load(rom_chkp_path)['model_state_dict'], strict=False)
        # to cuda and to bfloat16
        self.rom = self.rom.cuda().bfloat16()
        # to eval mode and disable gradient calculation
        self.rom = self.rom.eval()
        self.rom = self.rom.requires_grad_(False)
    
    def interpolate(self, tokenized_texts, encode_text_fn, assist_features):
        # tokenized_texts: (b, k, context_length)
        # encode_text_fn: function that takes tokenized_texts and returns features
        # assist_features: (b, k, assist_dim)
        # return: (b, input_dim)
        # log out the shape of assist_features
        # print("shape of assist_features:", assist_features.shape)
        # encode the tokenized_texts
        features = [encode_text_fn(text, normalize=True) for text in tokenized_texts] # [tensor(b, input_dim)]
        features = torch.stack(features, dim=1) # (b, k, input_dim)
        # print("shape of features:", features.shape)
        # features: (b, input_dim)
        # with torch.no_grad():
        features = self.rom(features, assist_features, normalize=True)
        return features
