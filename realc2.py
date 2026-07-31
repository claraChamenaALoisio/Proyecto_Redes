import numpy as np
import sys
sys.setrecursionlimit(2000)

# implements the product between a matrix and a vector
def producto_matriz_vector(A: [[int]], x: [int]) -> [int]:
    """
    Computes the matrix product Ax = y. \n
    A: (m, n)\n
    x: (n,)\n
    y: (m,)\n
    """
    m, n = A.shape
    nx = x.shape[0]
    if n != nx:
        print("Cannot compute the product with dimensions: ", n, " and ", nx)
        return

    y = np.zeros(m)
    for i in range(m):
        y[i] = np.sum(A[i, :]*x)

    y[np.abs(y) < 1e-15] = 0
    return y

# implements the matrix product of matrices
def producto_matricial(A: [[int]], B: [[int]]) -> [[int]]:
    """
    Computes the matrix product AB = C. \n
    A: (m, n) \n
    B: (n, k) \n
    C: (m, k) \n
    """
    ma, na = A.shape
    mb, nb = B.shape

    if na != mb:
        print("Cannot compute the product with dimensions: ", na, " and ", mb)
        return

    C = np.zeros((ma, nb))
    for j in range(nb):
        C[:, j] = producto_matriz_vector(A, B[:, j])

    C[np.abs(C) < 1e-15] = 0

    return C


def traspuesta(A):
    """
    Computes the transpose of a matrix A.\n
    If A is a 1D array, it is first converted into a column matrix.
    """
    # if A is 1D, we convert it into a column matrix
    if A.ndim == 1:
        A = A.reshape(A.shape[0], 1)

    n, m = A.shape
    At = np.zeros((m, n))

    # the i-th row is the i-th column of At
    for i in range(n):
        At[:, i] = A[i, :]

    return At


# Lab 1
def error(x: int, y: int) -> int:
    """
    Returns the absolute error between x and y.
    """
    # This is the absolute error; the usual definition would not use the absolute value
    return np.float64(np.abs((x - y)))


def error_relativo(x: int, y: int) -> int:
    """
    Returns the relative error between x and y.
    """
    return np.float64(np.abs((x - y)/x))


def matricesIguales(A: [[int]], B: [[int]]) -> bool:
    """
    Returns True if A and B have the same shape and are approximately equal
    within a given tolerance, False otherwise.
    """
    # A.shape == B.shape checks whether they are exactly the same size
    # .allclose() checks that all values in an iterable are approximately
    #  equal given a tolerance

    # if the numbers are very small, we assume them to be equal
    tol = 1e-8
    return A.shape == B.shape and np.allclose(A, B, atol=tol)


# LAB 2
def rota(theta: int) -> [[int]]:
    """
    Receives an angle theta and returns a 2x2 matrix that rotates a given vector by angle theta
    """
    R = np.array([[np.cos(theta), -1 * np.sin(theta)],
                 [np.sin(theta), np.cos(theta)]])
    return R


def escala(s: [int]) -> [[int]]:
    """
    Receives a sequence of numbers s and returns a square n x n matrix, where n is the size of s.
    The matrix scales component i of a vector in Rn by a factor s[i]
    """
    E = np.eye(len(s))
    for i in range((len(s))):
        E[i][i] = s[i]
    return E


def rota_y_escala(theta: int, s: [int]) -> [[int]]:
    """
    Receives an angle theta and a sequence of numbers s, and returns a 2 x 2 matrix that
    rotates the vector by angle theta and then scales it by a factor s
    """
    return producto_matricial(escala(s), rota(theta))


def afin(theta: int, s: [int], b: [int, int]) -> [[int]]:
    """
    Receives an angle theta, a sequence of numbers s (in R2), and a vector b (in R2), and
    returns a 3 x 3 matrix that rotates the vector by angle theta,
    then scales it by a factor s, and finally translates it by a fixed value b
    """
    R = np.array([[np.cos(theta), -1*np.sin(theta), 0],
                 [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    E = np.eye(3)
    E[0][0] = s[0]
    E[1][1] = s[1]
    M = np.eye(3)
    M[0][2] = b[0]
    M[1][2] = b[1]

    return producto_matricial(M, producto_matricial(E, R))  # M * E * R


def trans_afin(v: [int, int], theta: int, s: [int], b: [int, int]) -> [int, int]:
    """
    Applies an affine transformation (rotation, scaling, and translation) to vector v
    and returns the resulting 2D vector.
    """
    # the 2 x 2 affine part only needs the translation by b
    matriz_afin = afin(theta, s, b)

    v_ = np.array([v[0], v[1], 1])

    # we keep only the first 2 elements
    return producto_matriz_vector(matriz_afin, v_)[:2]

# LAB 3
def norma(x: [int], p: int) -> int:
    """
    Computes the p-norm of vector x. If p == 'inf', computes the infinity norm.
    """
    if p != 'inf':
        vector = np.array(x)
        valores_abs = np.abs(vector)
        elevo_a_p = np.power(valores_abs, p)
        suma = np.sum(elevo_a_p)
        return suma**(1/p)
    else:
        vector = np.array(x)
        valores_abs = np.abs(vector)
        return max(valores_abs)


def normaliza(X: [[int]], p: int) -> [int]:
    """
    Normalizes each vector (row) in X using the p-norm.
    Rows whose norm is zero are replaced with a zero vector.
    """
    normas = [norma(x, p) for x in X]
    normalizado = []
    for i in range(0, len(normas)):
        if normas[i] == 0:
            normalizado.append(np.zeros(len(normas)))
        else:
            normalizado.append(X[i] / normas[i])
    return normalizado


def normaExacta(A: [[int]], p=[1, 'inf']) -> [int]:
    """
    return list[ |A|_{1}, |A|_{inf} ]
    """
    # norm 1 - maximum column
    # we want the sum of each column with absolute-value elements
    # and keep the maximum

    if p in [1, 'inf']:
        pass

    elif p != [1, 'inf']:
        return None

    # We add this case because in lab 6 it is called with p = inf
    n, m = A.shape
    if (n, m) == (0, 0):
        return [0, 0]

    # np.sum adds up the elements of an array along the given axis,
    # and because of how numpy works, when you pass an array of arrays,
    # it applies np.sum to each element of the array
    # for example:
    # np.sum(np.array([[1,2], [3,4]]), axis = 0)
    # array([4, 6])
    sumas_columnas = np.sum(np.abs(A), axis=0)  # axis=0 for rows
    norma_1 = np.max(sumas_columnas)

    sumas_filas = np.sum(np.abs(A), axis=1)  # axis=1 for columns
    norma_inf = np.max(sumas_filas)

    if p == 1:
        return norma_1
    elif p == 'inf':
        return norma_inf
    else:
        return [norma_1, norma_inf]


def normaMatMC(A: [[int]], q: int, p: int, Np: int = 10000) -> (int, [int]):
    """
    Monte Carlo estimation of the induced matrix norm ||A||_{p,q}.
    Generates Np random vectors normalized in the p-norm, applies A to all of them,
    and returns the maximum q-norm obtained together with the vector that achieves it.
    """
    vectores_random = np.random.rand(Np, len(A))
    normas_p = np.array(normaliza(vectores_random, p))
    # The idea is to do everything at once and avoid loops
    # We compute A times all the vectors at once
    # A has shape (m, n), normas_p has shape (Np, n)
    # So normas_p.T has shape (n, Np)
    # The result will have shape (m, Np)
    A_array = np.array(A)
    m, n = A_array.shape

    # Vectorized matrix product: A @ normas_p.T
    # normas_p has shape (Np, n), we transpose it to (n, Np)
    todos_Av = producto_matricial(A_array, traspuesta(normas_p))  # (m, Np)

    # Compute all q-norms at once
    if q != 'inf':
        # Formula seen in class: (sum(|x_i|^q))^(1/q)
        normas_q_valores = np.sum(np.abs(todos_Av)**q, axis=0)**(1/q)
    else:
        # Infinity norm: max(|x_i|)
        normas_q_valores = np.max(np.abs(todos_Av), axis=0)

    # Find the maximum
    max_norma_indice = np.argmax(normas_q_valores)
    max_norma = normas_q_valores[max_norma_indice]

    return max_norma, normas_p[max_norma_indice]


def condMC(A: [[int]], p: int) -> int:
    """
    Estimates the condition number of A in the p-norm using the Monte Carlo norm estimate.
    Returns None if A has no inverse.
    """
    np.random.seed(0)
    inversa_de_A = inversa(A)
    if inversa_de_A is None:
        return None
    normaA = normaMatMC(A, p, p)[0]
    normaA_inv = normaMatMC(inversa_de_A, p, p)[0]
    return normaA * normaA_inv


def condExacta(A: [[int]], p: int) -> int:
    """
    Computes the exact condition number of A in the 1-norm or infinity-norm.
    Returns None if A has no inverse or if p is not 1 or 'inf'.
    """
    np.random.seed(0)
    if p == 1:

        ne = normaExacta(A)
        A_inv = inversa(A)

        if A_inv is None:
            return None

        nenumpy = normaExacta(A_inv)
        return ne[0] * nenumpy[0]

    elif p == 'inf':

        ne = normaExacta(A)
        A_inv = inversa(A)

        if A_inv is None:
            return None

        nenumpy = normaExacta(A_inv)
        return ne[1] * nenumpy[1]
    else:
        return None


# LAB 4
def calculaLU(A: [[int]]):
    """
    Computes the LU factorization of A \n
    Returns L, U, op_count
    """
    # If the matrix is None, we return the edge case
    if A is None:
        return (None, None, 0)

    n, m = A.shape
    cant_op = 0

    # If it isn't square, it cannot be factorized
    if m != n:
        print('Non-square matrix')
        return (None, None, 0)

    # We initialize L and U
    L = np.eye(n)
    U = A.copy()

    # We reduce the matrix forward
    for i in range(n):
        if abs(U[i, i]) < 1e-15:
            # We avoid divisions by zero or null pivots
            return (None, None, 0)

        # in numpy you can build arrays of indices
        j_indices = np.arange(i+1, n)
        L[j_indices, i] = U[j_indices, i] / U[i, i]

        U[i+1:, :] = U[i+1:, :] - L[i+1:, i:i+1] * U[i:i+1, :]

        # we count the operations
        for j in range(i+1, n):
            cant_op += 1 + j + j

    return L, U, cant_op


def res_tri(A: [[int]], b: [int], inferior=True):
    """
    Solves a triangular system Ax = b with A triangular.
    Returns x.
    """
    n = A.shape[0]
    x = np.zeros(n)

    if not inferior:
        # Upper triangular system: BACKWARD substitution
        for i in range(n - 1, -1, -1):
            if A[i, i] == 0:
                raise ZeroDivisionError
            x[i] = (b[i] - np.sum(A[i, i+1:] * x[i+1:])) / A[i, i]
    else:
        # Lower triangular system: FORWARD substitution
        for i in range(n):
            if A[i, i] == 0:
                raise ZeroDivisionError
            x[i] = (b[i] - np.sum(A[i, :i] * x[:i])) / A[i, i]

    return x


def inversa(A: [int]):
    """
    Computes the inverse of a matrix A if it exists. Returns None otherwise.
    """
    # If A is None, we return None
    if A is None:
        return None

    # The inverse only exists if the matrix is square
    n, m = A.shape
    if n != m:
        return None

    B = A.copy().astype(float)
    # After hours of fighting with this, we learned that this astype(float)
    # is necessary because numpy uses ints by default when copying,
    # and if we're going to do divisions, we lose precision

    L, U, _ = calculaLU(B)
    if L is None or U is None:
        return None

    A_inversa = np.zeros((n, n))
    I = np.eye(n)

    # We solve A * X = I  ->  first L * Y = I, then U * X = Y
    for i in range(n):
        e_i = I[:, i]
        y = res_tri(L, e_i, inferior=True)
        x = res_tri(U, y, inferior=False)
        A_inversa[:, i] = x

    return A_inversa


def calculaLDV(A: [[int]]):
    """
    Computes the LDV factorization such that A = LDV,\n
    with L lower triangular (with 1s on the diagonal), D diagonal, and V upper triangular.\n
    Returns (L, D, V), or (None, None, None) if it cannot be factorized.
    """
    if A is None:
        return (None, None, None)

    n, m = A.shape
    if n != m:
        return (None, None, None)

    # We use the already implemented LU factorization
    L, U, _ = calculaLU(A)
    if L is None or U is None:
        return (None, None, None)

    # D is the diagonal of U
    D = np.zeros((n, n))
    for i in range(n):
        D[i, i] = U[i, i]

    # If any diagonal entry is zero, it is not invertible -> we cannot build V = D^{-1} U
    for i in range(n):
        if D[i, i] == 0:
            return (None, None, None)

    # V is obtained by solving DV = U, but since D is diagonal:
    # each row i of V = row i of U / D[i,i]
    V = U.copy().astype(float)
    for i in range(n):
        V[i, :] = V[i, :] / D[i, i]

    return L, D, V


def esSDP(A: [[int]], atol=1e-8):
    """
    Checks whether A is symmetric positive definite using the LDV factorization.\n
    1) Checks symmetry within atol.\n
    2) Computes LDV and checks that the diagonal entries of D are all positive (greater than atol).
    """
    if A is None:
        return False

    # Symmetry check with the given tolerance
    if not np.allclose(A, traspuesta(A), atol=atol):
        return False

    L, D, V = calculaLDV(A)
    if L is None or D is None or V is None:
        return False

    # The diagonal entries of D must be strictly positive
    diag = np.diag(D)
    if np.any(diag <= atol):
        return False

    return True

# Lab 5
def QR_con_GS(A, tol=1e-12, retorna_nops=False):
    """
    A an m x n matrix. \n
    tol the tolerance used to filter out null entries in R. \n
    Can also return the number of operations performed, if specified. \n
    Returns matrices Q and R computed with Gram Schmidt (and, as an optional third argument, the number of operations).\n
    If it finds linearly dependent vectors (norm ~ 0),
    it leaves the corresponding column of Q as 0 to avoid division by zero.

    Additional notes: \n
    If we have matrices with more columns than rows, A won't be linearly independent \n
    that is, the vectors that are linearly dependent will become 0 once we subtract \n
    the projections of the others; this is now detected via: "norma_val > tol" \n

    Another thing we added is that in the main loop, instead of computing all the projections \n
    with the original vector and subtracting them all together at the end, we do it all as we \n
    go computing the projections.

    """
    m, n = A.shape
    cant_ops = 0

    Q = np.zeros((m, n))  # m x n
    R = np.zeros((n, n))  # n x n

    # Gram-Schmidt starts here
    a1_norma2 = np.sqrt(sum(A[:, 0]**2))
    R[0][0] = a1_norma2
    cant_ops += 2*m + 1  # m squared elements + m divisions

    if a1_norma2 > tol:
        Q[:, 0] = A[:, 0] / a1_norma2
        R[0][0] = a1_norma2
        cant_ops += 2*m + 1
    else:
        Q[:, 0] = 0  # stays at 0

    for j in range(1, n):
        qj_ = A[:, j]  # column j (has m elements)

        for k in range(0, j):
            R[k][j] = np.sum(qj_ * Q[:, k])
            qj_ = qj_ - R[k][j]*Q[:, k]
            cant_ops += 4*m  # inner product between m numbers

        norma_val = np.sqrt(np.sum(qj_**2))
        R[j][j] = norma_val
        # We only divide if the norm is significant
        if norma_val > tol:
            Q[:, j] = qj_ / norma_val
            cant_ops += 2*m + 1
        else:
            # If the vector is a linear combination of the previous ones (residual ~ 0),
            # we cannot normalize it. We leave Q[:, j] as 0
            Q[:, j] = 0

    # we filter
    R[np.abs(R) < tol] = 0

    if retorna_nops:
        return Q, R, cant_ops
    else:
        return Q, R


def QR_con_HH(A, tol=1e-12):
    """
    Computes the QR factorization of A using Householder reflections.\n
    Returns matrices Q and R.
    """
    m, n = A.shape
    R = A.copy().astype(float)
    Q = np.eye(m, dtype=float)

    iters = min(m, n)  # this is so it works with matrices of any size
    if m == n:
        iters = n - 1

    for k in range(iters):
        # we build the Householder vector u
        x = R[k:m, k]  # column vector x from the diagonal downward

        norma_x = np.sqrt(np.sum(x**2))
        if norma_x < tol:
            continue

        signo = np.sign(x[0]) if x[0] != 0 else 1  # sign and vector u

        u = x.copy()
        u[0] = x[0] + signo * norma_x

        norma_u = np.sqrt(np.sum(u**2))
        if norma_u < tol:
            continue

        u = u / norma_u  # 1D vector u of size (m-k)

        # we apply H to R without building the H matrix
        # H * R = (I - 2uuT) * R = R - 2 * u * (uT * R)
        # for each column j of R, we subtract 2 * u *
        for j in range(k, n):
            r_col = R[k:m, j]
            dot_prod = np.sum(u * r_col)
            R[k:m, j] = r_col - 2 * dot_prod * u

        # Q * H = Q * (I - 2uuT) = Q - 2 * (Q * u) * uT
        # for each ROW i of Q, we subtract 2 * (dot product row_i.u) * uT
        # we iterate over ALL rows of Q
        for i in range(m):
            q_row = Q[i, k:m]
            dot_prod = np.sum(q_row * u)

            # we update the row
            Q[i, k:m] = q_row - 2 * dot_prod * u

    R[np.abs(R) < tol] = 0

    return Q, R

def calculaQR(A, metodo='RH', tol=1e-12):
    """
    A an n x n matrix
    tol the tolerance used to filter out null entries in R
    metodo = ['RH','GS'] uses Householder reflectors (RH) or Gram Schmidt (GS) to perform the factorization
    returns matrices Q and R computed with Gram Schmidt (and, as an optional third argument, the number of operations)
    If the method is not among the options, returns None
    """
    if metodo == 'RH':
        return QR_con_HH(A, tol)
    elif metodo == 'GS':
        return QR_con_GS(A, tol, False)
    else:
        return None


def metpot2k(A: [[int]], tol=1e-15, K=1000):
    """
    Power method for A^2 (optimized).
    Computes the dominant eigenvalue and its eigenvector.
    """
    n = A.shape[0]

    # We initialize a random vector
    v = np.random.rand(n)
    v = v.reshape(-1, 1)
    norma_v = np.sqrt(np.sum(v**2))
    v = v / norma_v

    # We precompute A^2
    A2 = A @ A

    for k in range(int(K)):

        v_ = producto_matriz_vector(A2, v)

        # We normalize
        norma = np.sqrt(np.sum(v_**2))
        if norma < tol:
            # Null vector, there is no dominant eigenvalue
            return v, 0.0, 0

        v_ = v_ / norma

        # We compute convergence using the change in the vector instead of the difference with the error
        diferencia = v_ - v
        error = np.sqrt(np.sum(diferencia**2))
        v = v_

        if error < tol:
            break

    # We compute the eigenvalue
    Av = producto_matriz_vector(A, v)
    autoval = float(np.sum(traspuesta(v) * Av))

    return v, autoval, k + 1


def diagRH(A, tol=1e-15, K=1000):
    """
    Iterative diagonalization using Householder reflections.

    A: symmetric n x n matrix
    tol: tolerance
    K: maximum number of steps

    Returns:
    S: orthogonal matrix of eigenvectors
    D: diagonal matrix of eigenvalues such that A = S D S^t
    """
    # We check that A is square
    n, m = A.shape
    if n != m:
        return None

    # We check that A is symmetric
    if np.all(np.abs(A - traspuesta(A)) > tol):
        return None

    # We initialize S as the identity
    S = np.eye(n)
    A_ = A

    # We iterate n-1 times
    for i in range(n - 1):

        tam = n - i

        A_sub = A_[i:, i:]

        # We compute the dominant eigenvector of the submatrix
        v1, _, _ = metpot2k(A_sub, tol, K)

        # We make sure v1 is 1D
        if v1.ndim > 1:
            v1 = v1.reshape(-1)

        # We build the canonical vector e1
        e1 = np.zeros(tam)
        e1[0] = 1

        # We build the reflection for the submatrix
        diferencia = e1 - v1
        norma2_alcuadrado = np.sum(diferencia**2)

        # We don't want to divide by 0
        if norma2_alcuadrado < tol:
            H_sub = np.eye(tam)
        else:
            H_sub = np.eye(tam) - 2*np.outer(diferencia,
                                              diferencia)/norma2_alcuadrado

        # We build the Householder matrix
        H = np.eye(n)
        H[i:, i:] = H_sub

        # We update A_: H @A_*@H^t
        A_ = H @ (A_ @ traspuesta(H))

        # We update S by accumulating the transformations
        S = S @ H

    # D is the resulting diagonal matrix
    D = A_

    return S, D



def transiciones_al_azar_continuas(n):
    """
    n the number of rows (columns) of the transition matrix.
    Returns an n x n matrix T normalized by columns, with random entries in the interval [0,1]
    """

    random_mat = np.random.rand(n, n)
    res = np.zeros((n, n))
    for j in range(n):
        col = random_mat[:, j]
        suma = np.sum(col)
        res[:, j] = col / suma

    return res


def transiciones_al_azar_uniformes(n, thres):
    """
    n the number of rows (columns) of the transition matrix.
    thres probability that an entry is non-zero.
    Returns an n x n matrix T normalized by columns.
    Entry i,j is non-zero if the random number generated for i,j is less than or equal to thres.
    All elements in column j are equal (to 1 over the number of non-zero elements in the column).
    """
    random_mat = np.random.rand(n, n)
    res = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if random_mat[i][j] > thres:
                random_mat[i][j] = 0
            else:
                random_mat[i][j] = 1

    for j in range(n):
        col = random_mat[:, j]
        suma = np.sum(col)
        if suma == 0:
            # to avoid dividing by zero we handle this case
            # by giving the same value to every element of the column
            res[:, j] = 1.0 / n
        else:
            res[:, j] = col / suma

    return res


def nucleo(A, tol=1e-12):
    """
    A: m x n matrix
    tol: tolerance for assuming a vector is in the kernel.
    """
    m, n = A.shape

    AtA = producto_matricial(traspuesta(A), A)

    # We obtain eigenvectors and eigenvalues
    # We pass a fine tolerance to diagRH so it works properly
    autovectores, autovalores = diagRH(AtA, tol=1e-15)
    avals = np.diag(autovalores)

    indices_nucleo = []
    for i in range(len(avals)):
        # We use the tolerance from the nucleo function to filter
        if np.abs(avals[i]) <= tol:
            indices_nucleo.append(i)

    cant_nucleo = len(indices_nucleo)

    if cant_nucleo == 0:
        # we return a simple empty array so the test passes
        # assert S.shape[0] == 0
        res = np.array([])
    else:
        res = autovectores[:, indices_nucleo]

    return res


def crea_rala(listado, m_filas, n_columnas, tol=1e-15):
    """
    Receives a list "listado" with three elements: a list of i indices, a list of j indices, and a list of values A_ij of matrix A.
    Also receives the dimensions of the matrix via m_filas and n_columnas. Elements smaller than tol are discarded.
    Ideally, the list should only include positions corresponding to non-zero values. Returns a list with:
    - A dictionary {(i,j):A_ij} representing the non-zero elements of matrix A.
      Elements with magnitude smaller than tol are discarded by default.
    - A tuple (m_filas,n_columnas) giving the dimensions of the matrix.
    """
    res = {}

    if len(listado) != 0:
        indices_i, indices_j, elems = listado[0], listado[1], listado[2]
        for k in range(len(indices_i)):
            i = indices_i[k]
            j = indices_j[k]
            a = elems[k]
            if np.abs(a) >= tol:
                res[(i, j)] = a

    return [res, (m_filas, n_columnas)]


def multiplica_rala_vector(A: [[int]], v: [int]):
    """
    Receives a sparse matrix created with crea_rala and a vector v.
    Returns a vector w resulting from multiplying A by v.
    The guide states that w is of the same type as v, and v can be
    a one-dimensional numpy array or a list.
    """
    matriz, tam = A[0], A[1]
    # null matrix case
    if len(matriz) == 0:
        return [np.array([]), tam]
    else:

        """
        {(32, 3): 7, (16, 4): 0.5, (5, 7): 0.25}
        the product between matrix and vector is defined as

        w_i = sum(A[i][k]* v[k]) for the whole length K of the vector

        """
        res = np.zeros(tam[0])

        for tupla, elem in matriz.items():
            i, j = tupla[0], tupla[1]
            res[i] += elem*v[j]

        return res


# LAB 8
def svd_reducida(A, k="max", tol=1e-15):
    """
    A the matrix of interest (m x n)\n
    k the number of singular values (and vectors) to keep.\n
    tol the tolerance for considering a singular value equal to zero \n
    Returns hatU (an m x k matrix), hatSig (a vector of k singular values), and hatV (an n x k matrix)\n
    """
    m, n = A.shape
    At = traspuesta(A)

    if m >= n:
        S, D = diagRH(producto_matricial(At, A))
    else:
        S, D = diagRH(producto_matricial(A, At))

    md, nd = D.shape

    # if k = max, we want all the singular values different from 0
    if k == "max":
        k = 0
        # min(nd, md): the number of non-zero singular values can be smaller than the total number of eigenvalues
        for i in range(min(nd, md)):
            if D[i][i] > tol:
                k += 1
            else:
                break

    hatU = np.zeros((m, k))
    hatSig = np.zeros((k))
    hatV = np.zeros((n, k))

    for i in range(k):
        hatSig[i] = np.sqrt(D[i][i])

    if m >= n:
        # we already have V
        for i in range(k):
            hatV[:, i] = S[:, i]

        B = producto_matricial(A, hatV)

        for i in range(B.shape[1]):
            # we can safely divide because we removed all singular values equal to 0
            B[:, i] /= hatSig[i]
        hatU = B

    else:

        for i in range(k):
            hatU[:, i] = S[:, i]

        B = producto_matricial(At, hatU)

        for i in range(B.shape[1]):
            B[:, i] /= hatSig[i]
        hatV = B
    return hatU, hatSig, hatV


def cargarDataset(carpeta: str) -> [[int]]:
    """
    Receives the path to the directory containing the dataset \n
    Returns:      \n
        X_t: (1536, 2000) input of the example training embeddings \n
        Y_t: (2, 2000) outputs of the example training embeddings \n
        X_v: (1536, 1000) input of the validation embeddings \n
        Y_v: (2, 1000) outputs of the validation embeddings
    """
    # we load the data
    nombre = "efficientnet_b3_embeddings.npy"
    a_train = "/".join([carpeta, "train"])
    a_train_gato = "/".join([a_train, "cats", nombre])
    a_train_perro = "/".join([a_train, "dogs", nombre])

    a_val = "/".join([carpeta, "val"])
    a_val_gato = "/".join([a_val, "cats", nombre])
    a_val_perro = "/".join([a_val, "dogs", nombre])

    # cats and dogs together
    X_t_cats = np.load(a_train_gato)
    X_t_dogs = np.load(a_train_perro)

    # we add the dogs' columns
    X_t = np.hstack((X_t_cats, X_t_dogs))

    # cats and dogs together
    X_v_cats = np.load(a_val_gato)
    X_v_dogs = np.load(a_val_perro)

    # we add the dogs' columns
    X_v = np.hstack((X_v_cats, X_v_dogs))

    # Now we build Y_t and Y_v; for that we need the dimensions of the embeddings
    # we could hardcode them, but we think it's better to keep it generic
    col_cats_t = X_t_cats.shape[1]
    col_dogs_t = X_t_dogs.shape[1]
    col_cats_v = X_v_cats.shape[1]
    col_dogs_v = X_v_dogs.shape[1]

    Y_t = np.zeros((2, col_cats_t+col_dogs_t))
    Y_t[:, :col_cats_t] = np.array([[1], [0]])  # cats
    Y_t[:, col_cats_t:] = np.array([[0], [1]])  # dogs

    Y_v = np.zeros((2, col_cats_v+col_dogs_v))
    Y_v[:, :col_cats_v] = np.array([[1], [0]])  # cats
    Y_v[:, col_cats_v:] = np.array([[0], [1]])  # dogs

    return X_t, Y_t, X_v, Y_v


def calculaCholesky(X: [[int]]) -> [[int]]:
    """
    Receives a matrix X and returns its Cholesky decomposition.
    Returns None if it does not exist.
    """
    n, m = X.shape
    if not esSDP(X):
        return None
    else:
        L, D, V = calculaLDV(X)
        # we rewrite this to obtain Cholesky
        # LDV gives X^t X = L D V, but Cholesky is L L^t
        # so we group new_L = L * sqrt(D), and L^t is = (L * sqrt(D))^t
        D_raiz = np.sqrt(D)
        L = producto_matricial(L, D_raiz)
        return L


def pinvEcuacionesNormales(X, L, Y):
    """
    Receives the training matrices X, Y
    and the Cholesky matrix of X: L
    Returns W (m x n): the weight matrix that minimizes minW ||Y - WX||_{2}
    Cases:
    a) If rank(X) = p and n > p, then X+ = (X^T X)^-1 X^T
    b) If rank(X) = n and n < p, then X+ = X^T (XX^T)^-1
    c) If rank(X) = n and n = p, then X+ = X^-1
    """
    n, p = X.shape

    if n == p:
        X_inversa = inversa(X)
        W = producto_matricial(Y, X_inversa)
        return W

    nL, _ = L.shape

    # Case a) XtX: p x p (more columns than rows in X transposed)
    if nL == p:
        """
        we have L from XtX
        that is, XtX = LLt
        W = Y X+
        W = Y (XtX)^-1 X^T
        U = (XtX)^-1 X^T
        LLt U = X^T with XtX == LLt
        (1) L Z = X^T with Z = Lt U
        (2) Lt U = Z
        So
        W = Y U
        """
        Xt = traspuesta(X)
        # X^T has dimensions (p, n)
        # We solve L Z = X^T column by column
        Z = np.zeros((p, n))
        for j in range(n):
            Z[:, j] = res_tri(L, Xt[:, j], inferior=True)

        # We solve L^T U = Z column by column
        U = np.zeros((p, n))
        Lt = traspuesta(L)
        for j in range(n):
            U[:, j] = res_tri(Lt, Z[:, j], inferior=False)

        # We compute W = Y U
        W = producto_matricial(Y, U)
        return W

    # Case b) XXt: n x n (more rows than columns in X)
    if nL == n:
        """
        we are in the XXt case
        we have L from XXt
        W = Y X+ = Y X^T (XX^T)^-1
        W = Y V with V = X^T (XX^T)^-1
        V = X^T (XX^T)^-1
        V LLt = X^T, taking the transpose of both sides
        LLt V^T = X
        (1) L Z = X with Z = L^T V^T
        (2) L^T V^T = Z
        (3) V^T -> V
        (4) W = Y V
        """
        # X has dimensions (n, p)
        # We solve L Z = X column by column
        Z = np.zeros((n, p))
        for j in range(p):
            Z[:, j] = res_tri(L, X[:, j], inferior=True)

        # We solve L^T V^T = Z column by column
        Vt = np.zeros((n, p))
        Lt = traspuesta(L)
        for j in range(p):
            Vt[:, j] = res_tri(Lt, Z[:, j], inferior=False)

        V = traspuesta(Vt)
        W = producto_matricial(Y, V)
        return W


def pinvSVD(U, S, V, Y):
    """
    Receives U: nxk, S:kxk, V:pxk and Y:mxp \n
    S can be a diagonal matrix or a vector of singular values
    Returns W = Y @ V @ S^+ @ U^T
    """
    mu, nu = U.shape
    mv, nv = V.shape

    if S.ndim == 1:
        raise Exception("S must be a matrix!")

    # Invert S (pseudoinverse)
    k = S.shape[0]
    S_inv = np.zeros((k, nv))
    for i in range(k):
        if S[i, i] != 0:
            S_inv[i, i] = 1.0 / S[i, i]
        else:
            S_inv[i, i] = 0

    # X^+ = V @ S^+ @ U^T
    # W = Y @ X^+
    Ut = traspuesta(U)
    Smas = traspuesta(S_inv)
    Vsigma = producto_matricial(V, Smas)
    X_pinv = producto_matricial(Vsigma, Ut)
    W = producto_matricial(Y, X_pinv)
    return W


def pinvGramSchmidt(Q: [[int]], R: [[int]], Y) -> [[int]]:
    """
    Receives Q, R, Y: [[int]]. \n
    Returns: the weight matrix W computed from the QR factorization method \n with Gram Schmidt.

    """
    # We are solving on the right because in V R^t = Q, V is our unknown,
    # and in alc we know how to solve A x = b
    #  V R^t = Q <->   R V^t = Q^t
    #                   nr x mr  mr x mq   nq x mq
    Qt = traspuesta(Q)
    _, mq = Qt.shape
    _, mr = R.shape
    Vt = np.zeros((mr, mq))
    for i in range(mq):
        Vt[:, i] = res_tri(R, Qt[:, i], inferior=False)

    V = traspuesta(Vt)
    W = producto_matricial(Y, V)

    return W


def pinvHouseHolder(Q: [[int]], R: [[int]], Y: [[int]]) -> [[int]]:
    """
    Receives the training matrices Q, R and Y, and returns the weight matrix W
    computed from the QR factorization method
    """

    n_qr = min(R.shape)  # this will give 1536 for the X_train case

    # Q1t takes 1536 columns from Q
    Q1t = traspuesta(Q[:, :n_qr])

    # R1 is (1536, 1536)
    R1 = R[:n_qr, :n_qr]

    n, p = Q1t.shape  # (1536, 2000)
    Vt = np.zeros((n, p))

    for i in range(p):
        # R1 is square (1536,1536) and Q1t[:, i] has size 1536
        Vt[:, i] = res_tri(R1, Q1t[:, i], inferior=False)

    # V = X+ = (Vt)^T.
    V = traspuesta(Vt)

    # W = Y @ V
    W = producto_matricial(Y, V)

    return W
