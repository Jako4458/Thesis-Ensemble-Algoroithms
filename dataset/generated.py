import numpy as np
from sklearn.datasets import make_gaussian_quantiles

def generate_gaussian(x1_samples=200, x2_samples=300):
   X1, y1 = make_gaussian_quantiles(cov=2.,
                                 n_samples=x1_samples, n_features=2,
                                 n_classes=2, random_state=1)
   X2, y2 = make_gaussian_quantiles(mean=(3, 3), cov=1.5,
                                 n_samples=x2_samples, n_features=2,
                                 n_classes=2, random_state=1)
   X = np.concatenate((X1, X2))
   y = np.concatenate((y1, - y2 + 1))
   y = 2*y-1

   return X,y

def generate_spiral(n_points=300, noise=0.2):
   """
   Generates a two-class spiral dataset.

   Parameters:
   - n_points: int, the total number of points to generate for each class.
   - noise: float, the standard deviation of Gaussian noise to add to the spirals.

   Returns:
   - X: array of shape [n_samples, 2], the generated points.
   - y: array of shape [n_samples], the class labels (-1 or 1) for the points.
   """
   n = np.sqrt(np.random.rand(n_points, 1)) * 780 * (2*np.pi)/360
   d1x = -np.cos(n)*n + np.random.randn(n_points,1) * noise
   d1y = np.sin(n)*n + np.random.randn(n_points,1) * noise
   X = np.vstack((np.hstack((d1x,d1y)),np.hstack((-d1x,-d1y))))
   y = np.hstack((np.full(n_points, -1), np.full(n_points, 1)))

   return X, y

import numpy as np
import matplotlib.pyplot as plt

def generate_circular(n_points=300, radius=5, noise=0.5):
    """
    Generates a two-class dataset with one class inside a circle and 
    another class in a circular band around it.

    Parameters:
    - n_points: int, the total number of points to generate for each class.
    - radius: float, the radius of the inner circle separating the two classes.
    - noise: float, the standard deviation of Gaussian noise to add to the points.

    Returns:
    - X: array of shape [n_samples, 2], the generated points.
    - y: array of shape [n_samples], the class labels (0 or 1) for the points.
    """
    # Inner circle
    theta = np.random.rand(n_points) * 2 * np.pi
    inner_r = np.sqrt(np.random.rand(n_points)) * radius
    inner_x = inner_r * np.cos(theta)
    inner_y = inner_r * np.sin(theta)
    
    # Outer circle
    outer_r = np.sqrt(np.random.rand(n_points) + 1) * radius  # Ensure outer radius is always larger
    outer_x = outer_r * np.cos(theta) + np.random.randn(n_points) * noise
    outer_y = outer_r * np.sin(theta) + np.random.randn(n_points) * noise

    X_inner = np.vstack((inner_x, inner_y)).T
    X_outer = np.vstack((outer_x, outer_y)).T
    X = np.vstack((X_inner, X_outer))
    y = np.hstack((np.zeros(n_points), np.ones(n_points)))

    return X, y