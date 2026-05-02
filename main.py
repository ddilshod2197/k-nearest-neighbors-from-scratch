import numpy as np

class KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)

    def _predict(self, x):
        distances = [self._euclidean_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        most_common = np.bincount(k_nearest_labels).argmax()
        return most_common

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

# Misol
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

knn = KNN(k=5)
knn.fit(X_train, y_train)
predictions = knn.predict(X_test)

print(predictions)
```

Kodda quyidagilar mavjud:

1. `KNN` classi yaratildi, unda `fit` va `predict` metodlari mavjud.
2. `fit` metodida, o'rganilayotgan ma'lumotlar `X_train` va `y_train` o'zgaruvchilariga yuklangan.
3. `predict` metodida, `X` ma'lumotlariga uchun `y` qiymatlarini aniqlaydi.
4. `_predict` metodida, `X` ma'lumotlariga eng yaqin `k` ta ma'lumotlarini topadi va ularning `y` qiymatlarini hisoblaydi.
5. `_euclidean_distance` metodida, ikki ma'lumotlararo Euclid masofasini hisoblaydi.
6. Misolda, `iris` ma'lumotlarini yuklaymiz, undan `X` va `y` ma'lumotlarini ajratib olamiz.
7. `X_train` va `y_train` ma'lumotlarini o'rganib, `X_test` va `y_test` ma'lumotlariga uchun `y` qiymatlarini aniqlaymiz.
