import numpy as np

# ----------------------------
# 1) 데이터 로드 (numpy only)
# ----------------------------
def load_iris_csv(path="Iris.csv"):
    '''
    신경망이 바로 쓸 수 있는 숫자 형태로 바꿔서 반환
    
    :param path: csv 경로
    return
      x: 입력데이터 (float)
      y: 정수라벨 (0,1,2)
      classes: 클래스 이름 목록 (['Iris-setosa', ...])
    '''
    # 1) 수치 컬럼 (Id + 4 features) 읽기
    ##### genfromtxt: 문자열, 숫자 혼합 csv 처리 가능
    # csv 파일에서 숫자 컬럼만 읽어서 numpy배열로 만든다.
    # id, 꽃받침길이, 꽃받침너비, 꽃잎길이, 꽃잎너비
    num = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(0,1,2,3,4))
    # delimiter="," 쉼표로 구분된 파일
    # skip_header=1 첫번째 줄(컬럼명에 해당) 건너뜀
    # usecols=(...) 지정한 열 읽기

    print(num.shape) # (5,150) >> 2차원 배열(numpy)

    X = num[:, 1:5].astype(np.float32)  # 전체행, 열은 1~5열까지 >> (N,4)
    ####### 신경망 계산은 float 계산이고 float64는 불필요하게 메모리 낭비를 하기 떄문에 
    ####### 👉 딥러닝에서 astype(np.float32)는 사실상 상식 #######
    # id컬럼 제거하여 꽃 특성을 4개 추출하고, 자료형을 float32로 통일

    # 2) 라벨(문자열) 읽기
    y_str = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(5,), dtype=str)
    # Species 컬럼만 읽음.
    # ['Iris-setosa', 'Iris-setosa', ..., 'Iris-virginica']


    # 3) 라벨 인코딩
    # 문자열 클래스 라벨을 신경망이 계산할 수 있는 정수라벨로 바꾸는 것
    classes = np.unique(y_str) # y_str에서 중복 제거(set처럼 만든다?)
    '''
    classes = ['setosa', 'versicolor', 'virginica']

    '''
    class_to_int = {c:i for i, c in enumerate(classes)}
    '''
    {
  'setosa': 0,
  'versicolor': 1,
  'virginica': 2
    }
    '''
    y = np.array([class_to_int[s] for s in y_str], dtype=np.int64)  # (N,)
    print(X)
    print(y)
    print(classes)
    return X, y, classes

def one_hot(y, num_classes):
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out

def stratified_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    train_idx, test_idx = [], []

    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])

    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def standardize_fit(X): # 입력: x에 대한 훈련데이터
    mean = X.mean(axis=0) # 입력 
    std = X.std(axis=0) # 표준편차 (참고: 분산은 var)
    std = np.where(std == 0, 1.0, std) # numpy 반복에서의 삼항연산자느낌..
    return mean, std # x에 대한 평균과 표준편차 반환

def standardize_transform(X, mean, std):
    '''
    데이터 전처리 작업
    - 서로 다른 특성(petal, sepal 등)의 값 범위가 다르면
      가중치 계산에서 숫자가 큰 특성이 더 큰 영향을 주게 됨
    - 이를 방지하기 위해 각 특성을 평균 0, 표준편차 1 기준으로 변환
    - 모든 특성이 비슷한 스케일에서 학습되도록 만들어
      MLP 학습을 안정적으로 하기 위한 전처리 단계

    - petal 데이터와 sepal 데이터의 스케일을 맞춰주기 위해서....
    - 예를들어 petal 데이터는 1~7, sepal 데이터는 0.5~1.0 에 분포한다면 petal 이 더 영향력을 미칠 수 있기 때문에
    두 특성이 모델에 미치는 영향력을 비슷하게 하기 위한 작업 (숫자가 커지면 연산에 더 크게 작용할 수 있음)
    '''

    return (X - mean) / std

# ----------------------------
# 2) MLP (numpy only)
# ----------------------------
def relu(x): # 활성화함수
    return np.maximum(0.0, x)

def relu_grad(x):
    return (x > 0.0).astype(np.float32)

def softmax(logits):
    # 안정화
    z = logits - np.max(logits, axis=1, keepdims=True) 
    # [1000,1002,998] - 1002 = [-2 0 -4]
    # 빼주는 이유는 overflow 방지(숫자가 너무 크면 지수함수 때문에 기하급수적으로 숫자가 커질 수 있음)
    expz = np.exp(z)  # exp(x) = e^x, 큰 점수는 크게, 작은점수는 작게 만듦(최대 1)
    return expz / np.sum(expz, axis=1, keepdims=True)
    # softmax 모든 수의 합은 1


def cross_entropy(probs, y_onehot, eps=1e-12):
    '''
    정답 확률을 벌점으로
    
    :param probs: Description
    :param y_onehot: Description
    :param eps: Description
    '''
    # mean over batch
    probs = np.clip(probs, eps, 1.0) # 로그 0이 안되도록 하는 안전장치(0을 아주 작은 값으로=eps)
    # clip(arr, min, max) min보다 작은값은 min으로 만들어주고 max보다 큰 값은 max로 만들어줌
    return -np.mean(np.sum(y_onehot * np.log(probs), axis=1))

class MLP:
    def __init__(self, in_dim=4, h1=32, h2=32, out_dim=3, seed=42):
        '''
        Docstring for __init__
        
        :param self: Description
        :param in_dim: 입력 차원 수 (Iris → 4개 특성)
        :param h1: 첫 번째 은닉층 뉴런 수
        :param h2: 두 번째 은닉층 뉴런 수
        :param out_dim: 출력 차원 (클래스 수 = 3)
        :param seed: 난수 고정용 (재현성)
        '''
        rng = np.random.default_rng(seed) # seed 고정 → 항상 같은 초기 가중치? 난수를 만들어주는 객체
        print(rng, "난수입니다.")

        # He init for ReLU
        # W는 가중치
        '''
        W1	입력층 → 은닉층1
        W2	은닉층1 → 은닉층2
        W3	은닉층2 → 출력층
        '''
        self.W1 = (rng.standard_normal((in_dim, h1)).astype(np.float32) * np.sqrt(2.0 / in_dim))
        self.b1 = np.zeros((1, h1), dtype=np.float32)

        self.W2 = (rng.standard_normal((h1, h2)).astype(np.float32) * np.sqrt(2.0 / h1))
        self.b2 = np.zeros((1, h2), dtype=np.float32)

        self.W3 = (rng.standard_normal((h2, out_dim)).astype(np.float32) * np.sqrt(2.0 / h2))
        self.b3 = np.zeros((1, out_dim), dtype=np.float32)

        # Adam states
        self.m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.t = 0

    def params(self):
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }

    def forward(self, X):
        z1 = X @ self.W1 + self.b1 # 입력*가중치 행렬곱 + b
        a1 = relu(z1) # 활성화함수 적용
        z2 = a1 @ self.W2 + self.b2 # 
        a2 = relu(z2)
        z3 = a2 @ self.W3 + self.b3
        p = softmax(z3)
        cache = (X, z1, a1, z2, a2, z3, p)
        return p, cache

    def backward(self, cache, y_onehot, weight_decay=0.0):
        X, z1, a1, z2, a2, z3, p = cache
        B = X.shape[0]

        # softmax + cross-entropy gradient: (p - y)/B
        dz3 = (p - y_onehot) / B  # (B,3)

        dW3 = a2.T @ dz3 + weight_decay * self.W3
        db3 = np.sum(dz3, axis=0, keepdims=True)

        da2 = dz3 @ self.W3.T
        dz2 = da2 * relu_grad(z2)

        dW2 = a1.T @ dz2 + weight_decay * self.W2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_grad(z1)

        dW1 = X.T @ dz1 + weight_decay * self.W1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        return grads

    def adam_step(self, grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        # 경사하강법(SGD) 대신 사용하는 optimizer 알고리즘
        # 가중치를 업데이트하는 알고리즘(경사하강법보다 덜 까다롭고 더 안정적으로 잘 됨?)
        # 경사하강법은 adam보다 학습률 튜닝이 민감함

        '''
        1) Adam으로 빠르게 학습
        2) 성능 어느 정도 나오면
        3) SGD + 작은 lr로 스위치
        '''
        self.t += 1
        for k, param in self.params().items():
            g = grads[k]
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g * g)

            mhat = self.m[k] / (1 - beta1 ** self.t)
            vhat = self.v[k] / (1 - beta2 ** self.t)

            param -= lr * mhat / (np.sqrt(vhat) + eps)

    def predict(self, X):
        p, _ = self.forward(X)
        return np.argmax(p, axis=1)

# ----------------------------
# 3) 학습 루프
# ----------------------------
def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))

def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def train_numpy_mlp(
    X_train, y_train, X_test, y_test,
    hidden1=32, hidden2=32,
    lr=1e-3, epochs=300, batch_size=16,
    weight_decay=0.0, seed=42
):
    num_classes = int(np.max(y_train) + 1)
    y_train_oh = one_hot(y_train, num_classes)

    model = MLP(in_dim=X_train.shape[1], h1=hidden1, h2=hidden2, out_dim=num_classes, seed=seed)
    rng = np.random.default_rng(seed)

    n = X_train.shape[0]
    steps = int(np.ceil(n / batch_size))

    for epoch in range(1, epochs + 1):
        # shuffle
        idx = np.arange(n)
        rng.shuffle(idx)
        Xs = X_train[idx]
        ys = y_train_oh[idx]

        epoch_loss = 0.0
        for s in range(steps):
            start = s * batch_size
            end = min(n, (s + 1) * batch_size)
            xb = Xs[start:end]
            yb = ys[start:end]

            p, cache = model.forward(xb)
            loss = cross_entropy(p, yb)
            grads = model.backward(cache, yb, weight_decay=weight_decay)
            model.adam_step(grads, lr=lr)
            epoch_loss += loss

        if epoch % 25 == 0 or epoch == 1:
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            train_acc = accuracy(y_train, y_pred_train)
            test_acc = accuracy(y_test, y_pred_test)
            print(f"Epoch {epoch:4d} | loss {epoch_loss/steps:.4f} | train_acc {train_acc:.4f} | test_acc {test_acc:.4f}")

    return model

# ----------------------------
# 4) 실행
# ----------------------------
if __name__ == "__main__":
    X, y, classes = load_iris_csv("Iris.csv")
    '''
    X: 입력데이터
    y: 출력데이터(0,1,2)
    classes: 실제 출력데이터에 대한 문자열 (iris 어쩌구 저쩌구)
    '''

    # split
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, seed=42)

    # standardize (train 기준)
    mean, std = standardize_fit(X_train) # 입력 훈련데이터에 대한 평균과 표준편차 구하기
    X_train = standardize_transform(X_train, mean, std)
    X_test = standardize_transform(X_test, mean, std)

    model = train_numpy_mlp(
        X_train, y_train, X_test, y_test,
        hidden1=32, hidden2=32,
        lr=1e-3, epochs=300, batch_size=16,
        weight_decay=1e-4, seed=42
    )

    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, num_classes=len(classes))

    print("\nClasses:", list(classes))
    print(f"Final Test Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", cm)
