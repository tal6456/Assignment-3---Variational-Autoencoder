r"""
Use this module to write your answers to the questions in the notebook.

Note: Inside the answer strings you can use Markdown format and also LaTeX
math (delimited with $$).
"""


CUSTOM_DATA_URL = None


def vae_hyperparams():
    hypers = dict(
        batch_size=0, h_dim=0, z_dim=0, x_sigma2=0, learn_rate=0.0, betas=(0.0, 0.0),
    )
    # TODO: Tweak the hyperparameters to generate a former president.
    # ====== YOUR CODE: ======
    hypers['batch_size'] = 32
    hypers['h_dim'] = 1024
    hypers['z_dim'] = 128
    hypers['x_sigma2'] = 0.001
    hypers['learn_rate'] = 0.0002
    hypers['betas'] = (0.5, 0.999)
    # ========================
    return hypers


part2_q1 = r"""
**Your answer:**
The $\sigma^2$ hyperparameter (`x_sigma2`) controls the variance of the observation model $p_{\beta}(X|Z)$. In the loss function, it acts as a weighting factor that scales the data-reconstruction loss relative to the KL divergence loss.

* **Low values:** A lower $\sigma^2$ increases the weight of the reconstruction error. The model will focus heavily on memorizing and accurately reproducing the training images (pixel-perfect matching). This often leads to sharper generated images but can result in overfitting, a poorly structured latent space, and worse generalization when sampling new points.
* **High values:** A higher $\sigma^2$ decreases the relative weight of the reconstruction loss, forcing the model to focus more on minimizing the KL divergence. This encourages a smoother, more continuous latent space that perfectly matches the prior $\mathcal{N}(0, I)$. However, because the model cares less about exact reconstruction, the generated images tend to be blurry and lack fine details.
"""

part2_q2 = r"""
**Your answer:**
The VAE loss consists of two complementary terms:
1.  **Reconstruction Loss:** This term penalizes the model when the generated image $\Psi_{\beta}(z)$ does not match the original input $x$. Its purpose is to ensure the Decoder learns to generate meaningful data that resembles the training set.
2.  **KL Divergence Loss:** This term acts as a regularizer. It measures how much the learned posterior distribution $q_{\alpha}(Z|x)$ deviates from the standard normal prior $p(Z) = \mathcal{N}(0,I)$.

**Effect on Latent Space:** Without the KL term, the Encoder would map inputs to disjoint, tiny regions in the latent space to minimize reconstruction error (acting like a lookup table). The KL divergence forces the distributions of different inputs to "spread out" and overlap, pulling them towards the origin (mean 0) and giving them a spherical shape (variance 1).

**Benefit:**
This regularization creates a **continuous and structured latent space** without "gaps". Consequently, we can sample any random point from $\mathcal{N}(0, I)$ during inference, and the Decoder will smoothly interpolate and generate a valid, realistic image, making the VAE a true generative model.
"""

part2_q3 = r"""
**Your answer:**
We start by maximizing the evidence distribution $p(X)$ because training a generative model is fundamentally a Maximum Likelihood Estimation (MLE) problem. 

The probability $p(X)$ represents the likelihood of observing our training data (e.g., images of George W. Bush) under the current model parameters. By maximizing this likelihood, we are tuning our model to make the training data as "probable" as possible. Since calculating the exact $p(X)$ requires an intractable integral over all possible latent variables $Z$, we cannot maximize it directly. Instead, we derive and maximize a tractable lower bound for it (the Evidence Lower Bound, ELBO), which mathematically translates to minimizing the VAE loss function.
"""

part2_q4 = r"""
**Your answer:**
We model the log-variance $\log(\sigma^2_{\alpha})$ rather than the variance directly for numerical stability and unconstrained optimization. 

Mathematically, variance $\sigma^2$ must be strictly positive. If our neural network were to output $\sigma^2$ directly, we would need to apply a constrained activation function (like ReLU or Softplus) to ensure the output never falls below zero. This can lead to dead gradients or optimization instability. 
By predicting the log-variance, the neural network's output can span the entire real number line $(-\infty, \infty)$ without any restrictions. We can then safely recover the strictly positive variance during the forward pass by applying the exponential function: $\sigma^2 = \exp(\log(\sigma^2))$.
"""

# ==============
