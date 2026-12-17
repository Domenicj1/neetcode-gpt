import numpy as np # for math with arrays
from numpy.typing import NDArray


class Solution:
    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        sum_z_exponentiated = 0.0
        max_z = np.max(z)
        exponentiated_z = []
        softmax_z = []
        
        for logit in z:
            z_exp = np.exp(logit - max_z)
            sum_z_exponentiated += z_exp
            exponentiated_z.append(z_exp)
        for score in exponentiated_z:
            softmax_z.append(score/sum_z_exponentiated)
        
        return np.round(softmax_z, 4)
