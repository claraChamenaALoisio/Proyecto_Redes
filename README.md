# Spanish Version (english below)
# Trabajo Práctico: Red Neuronal Lineal

**Álgebra Lineal Computacional — 2do Cuatrimestre 2025**
**Universidad de Buenos Aires — Facultad de Ciencias Exactas y Naturales**

## Introducción y Objetivos

El grupo debe aplicar las técnicas de la materia Álgebra Lineal Computacional y el módulo `alc.py` (aquí implementado en `realc.py`) construido durante el curso del laboratorio para la resolución de la consigna de este Trabajo Práctico.

## Aprendizaje de la Red Neuronal Lineal

En el presente Trabajo Práctico se va a utilizar un ajuste de los pesos de la matriz `W` utilizando los métodos vistos en la materia. El método elegido estará apoyado en los Mínimos Cuadrados, y el cálculo de la Pseudo-Inversa.

A partir de la norma de Frobenius $\|M\|_F^2$ de una matriz $M \in \mathbb{R}^{p \times q}$ tal que:

$$
\|M\|_F^2 = \|(m_{ij})\|_F^2 = \sum_{i=1}^{p}\sum_{j=1}^{q} m_{ij}^2
$$

Luego, la ecuación de $E(W)$ se puede expresar:

$$
E(W) = \frac{1}{p}\|Y - WX\|_F^2
$$

A partir de esta formulación, una regla de aprendizaje basada en la utilización de la pseudo-inversa de Moore-Penrose puede escribirse como:

$$
W = Y X^+
$$

donde $X^+$ es la pseudo-inversa de $X$. Esta elección para $W$ minimiza el error cuadrático medio.

## Transfer Learning

En este TP se utiliza un set de imágenes como entrada al sistema de clasificación. El objetivo es identificar el contenido de cada imagen de este dataset. Dado que en la práctica la conversión del contenido visual de una imagen es una especialidad completa del procesamiento de imágenes y aprendizaje automático, se toma un atajo utilizando el Transfer Learning para "convertir" una imagen en un vector de características.

El Transfer Learning es una de las técnicas más poderosas y utilizadas en el campo del Deep Learning. En lugar de entrenar una red neuronal desde cero, lo que exigiría una enorme cantidad de datos y recursos computacionales, se aprovecha el "conocimiento" adquirido por un modelo que ya ha sido entrenado en un dataset a gran escala (como ImageNet).

En este trabajo práctico se utiliza un modelo pre-entrenado de última generación, EfficientNet, para resolver un problema de clasificación de imágenes con un dataset más pequeño. El objetivo es entender cómo adaptar la capa final de clasificación para una nueva tarea, entrenando únicamente una fracción mínima de los parámetros del modelo.

### Dataset de imágenes

El dataset está compuesto de fotografías categorizadas en 2 categorías: perros y gatos. El set completo contiene 3.000 imágenes de entrenamiento y 2.000 imágenes de test o validación.

El cuerpo del modelo EfficientNet-b3 se puede representar como una función no lineal $b$ tal que al pasarle como entrada una imagen $I_i$ genera un embedding de salida $\mathbf{x}_i$:

$$
b(I_i) = \mathbf{x}_i, \; \forall I_i \in \mathcal{H}, \; \mathbf{x}_i \in \mathbb{R}^{1536}
$$

Cada imagen $I_i$ tiene asociada la clase correspondiente al animal, generando una tupla $(I_i, t)$ con $t \in \{0, 1\}$. Agregando la clase del animal a la imagen y al embedding como un supra-índice, queda:

$$
b(I_i^t) = \mathbf{x}_i^t, \; \forall I_i^t \in \mathcal{H}, \; \mathbf{x}_i^t \in \mathbb{R}^{1536}, \; t \in \{0, 1\}
$$

La tarea de transfer learning (o finetuning) consiste en reemplazar la capa `head` del fully connected $W$ por una nueva matriz $W_{ft}$ tal que:

$$
W_{ft}\,\mathbf{x}_i^t = \mathbf{e}_t
$$

donde $\mathbf{e}_t$ es un vector canónico con todos los valores iguales a cero, excepto en el índice $t$ que tiene valor 1.

## Resolución de la Capa Densa de salida

Se presentan tres opciones de algoritmos para calcular los pesos de la última capa densa en la matriz $W$. Los algoritmos se basan en el cálculo de la Pseudo-Inversa de la matriz de embeddings, pero utilizando diferentes descomposiciones matriciales.

### Algoritmo 1 — Fully Connected Lineal con Cholesky en Rango Completo

**Require:** Dada $X \in \mathbb{R}^{n \times p}$ y $Y \in \mathbb{R}^{m \times p}$
**Ensure:** Solución $W$ del problema $\min_W \|Y - WX\|_2$

1. a- Si $\text{rango}(X) = p$ y $n > p$, entonces $X^+ = (X^TX)^{-1}X^T$.
2. b- Si $\text{rango}(X) = n$ y $n < p$, entonces $X^+ = X^T(XX^T)^{-1}$.
3. c- Si $\text{rango}(X) = n$ y $n = p$, entonces $X^+ = X^{-1}$.
4. Calcular $W = YX^+$:
   - para (a), resolver el sistema $(X^TX)U = X^T$ aplicando Cholesky a $(X^TX)$. Luego despejar $W$ de $W = YU$.
   - para (b), resolver el sistema $V(XX^T) = X^T$ aplicando Cholesky a $(XX^T)$. Luego despejar $W$ de $W = YV$.
   - para (c), despejar $W$ de $WX = Y$.

### Algoritmo 2 — Fully Connected Lineal con Descomposición en Valores Singulares

**Require:** Dada $X \in \mathbb{R}^{n \times p}$ con $n < p$, $\text{rango}(X) = n$ (rango completo) y $Y \in \mathbb{R}^{m \times p}$
**Ensure:** Solución del problema $\min_W \|Y - WX\|_2$

1. Calcular la Descomposición en Valores Singulares de $X$ tal que $X = U\Sigma V^T$ donde $U \in \mathbb{R}^{n \times n}$ y $V \in \mathbb{R}^{p \times p}$ son ortogonales y

$$
\Sigma = \begin{bmatrix}\Sigma_1 & 0\end{bmatrix}, \qquad
\Sigma_1 = \begin{bmatrix}
\sigma_1 & 0 & \dots & 0\\
0 & \sigma_2 & \dots & 0\\
\vdots & & \ddots & \\
0 & 0 & \dots & \sigma_n
\end{bmatrix} \in \mathbb{R}^{n \times n}
$$

2. Calcular $X^+ = V\Sigma^+U^T$ donde $\Sigma^+ = \begin{bmatrix}\Sigma_1^{-1}\\0\end{bmatrix}$

3. Calcular la solución dada por $W = YV\Sigma^+U^T$ para ello:
   - Particionar las matrices $U$ y $V$ en columnas: $U = [U_1\;U_2]$ y $V = [V_1\;V_2]$.
   - Calcular el producto $V\Sigma^+ = \begin{bmatrix}V_1 & V_2\end{bmatrix}\begin{bmatrix}\Sigma_1^{-1}\\0\end{bmatrix} = \begin{bmatrix}V_1\Sigma_1^{-1} + 0\end{bmatrix}$
   - Finalmente $V\Sigma^+U^T = \begin{bmatrix}V_1\Sigma_1^{-1}\end{bmatrix}\begin{bmatrix}U_1^T\end{bmatrix} = \begin{bmatrix}V_1\Sigma_1^{-1}U_1^T\end{bmatrix}$ para encontrar $W$

### Algoritmo 3 — Fully Connected Lineal con Descomposición QR

**Require:** Dada $X \in \mathbb{R}^{n \times p}$ y $Y \in \mathbb{R}^{m \times p}$
**Ensure:** Solución del problema $\min_W \|Y - WX\|_2$

1. Vamos a resolver la solución a derecha $X^+ = X^T(XX^T)^{-1}$.
2. Dado que $X \in \mathbb{R}^{n \times p}$ con $n < p$, $\text{rango}(X) = n$ (rango completo), calculamos QR sobre $X^T$: $X^T = QR$ usando Householder (o Gram-Schmidt).
3. Sustituir en $X^+$: $X^+ = (QR)^{-}\left((R^TQ^T)(QR)\right)^{-1} = Q\left(R^T\right)^{-1}$
4. Multiplicamos ambos lados a la derecha por $R^T$: $X^+R^T = Q$.
5. Llamamos $V = X^+$ y resolvemos para $V$ en $VR^T = Q$.
6. Obtenemos $W = YV$.

## Enunciado

El TP busca que se utilicen las funciones desarrolladas durante el curso del laboratorio y volcadas en el módulo `alc.py`. Estas funciones están pensadas para reemplazar la librería `numpy` de Python, de la cual no está permitido utilizar las funciones ya marcadas en los laboratorios.

Los materiales utilizados para el TP son los siguientes:

- `dataset-cats-dogs.zip`: Es el dataset de los embeddings ya calculados del dataset de entrenamiento (train) y validación (val) utilizando el modelo EfficientNet.

### 1. Lectura de datos

a. Implementar la función `cargarDataset(carpeta)` que devuelve las siguientes matrices $X_t, Y_t, X_v, Y_v$. Las matrices $(X_t, Y_t)$ corresponden a los ejemplos de entrenamiento conteniendo los embeddings de los gatos y perros juntos. Cada columna de la matriz corresponde a un embedding. La matriz $Y_t$ debe generarse a partir de la lectura de los archivos de entrenamiento. Cada columna de $Y_t$ tiene 2 elementos valiendo 0 o 1 dependiendo de la clase a la que pertenece el embedding. Por ejemplo, un $y_i$ de un gato debería ser $y_i = [1, 0]^T$, y otro de un perro: $y_j = [0, 1]^T$.

### 2. Ecuaciones Normales

a. Implementar el algoritmo 1 que resuelve el cálculo de los pesos $W$ utilizando las ecuaciones normales para la resolución de la pseudo-inversa. La función se denomina `pinvEcuacionesNormales(X, L, Y)`. La función recibe $X$, la matriz de embeddings, $L$ la matriz de Cholesky, y $Y$ la matriz de targets de entrenamiento. La función devuelve $W$. La función de Cholesky que calcula la $L$ debe ser la implementación propia del grupo.

### 3. Descomposición en Valores Singulares

a. Implementar el algoritmo 2 que obtiene los pesos $W$ utilizando la Descomposición en Valores Singulares para la resolución de la pseudo-inversa. La función para calcular $U, S, V$ debe ser la implementación propia del grupo. La función se denomina `pinvSVD(U, S, V, Y)`. La función recibe las matrices $U, S, V$ de la descomposición SVD, y $Y$ la matriz de targets de entrenamiento. La función devuelve $W$.

### 4. Descomposición QR

Implementar el algoritmo 3 que calcula los pesos $W$ a través de la descomposición QR.

a. **HouseHolder**: la función se denomina `pinvHouseHolder(Q, R, Y)`. La función recibe las matrices $Q, R$ de la descomposición QR utilizando HouseHolder, y $Y$ la matriz de targets de entrenamiento. La función devuelve $W$.

b. **Gram-Schmidt**: la función se denomina `pinvGramSchmidt(Q, R, Y)`. La función recibe las matrices $Q, R$ de la descomposición QR utilizando GramSchmidt clásico, y $Y$ la matriz de targets de entrenamiento. La función devuelve $W$.

### 5. Pseudo-Inversa de Moore-Penrose

a. Implementar la función `esPseudoInversa(X, pX, tol=1e-8)`, que reciba dos matrices y devuelva `True` si verifican las condiciones de Moore-Penrose. En caso contrario devolver `False`.

### 6. Evaluación y Benchmarking

a. Para cada método de resolución de la $W$ de los ítems anteriores, generar una matriz de confusión evaluando a partir de los pares de embeddings de validación o testing $(X_v, Y_v)$.

b. Presentar una tabla comparativa de los resultados de cada metodología donde en las columnas se debe mostrar la performance en clasificación.

### 7. Síntesis final

Habiendo obtenido las tablas de resultados, analizar la performance de cada metodología y las posibles diferencias encontradas. El texto debe ser de alrededor de 400 palabras.

## Estructura del repositorio

- `realc.py`: módulo con las funciones de álgebra lineal implementadas por el grupo (equivalente a `alc.py`), incluyendo entre otras: `producto_matriz_vector`, `producto_matricial`, `traspuesta`, `calculaLU`, `inversa`, `calculaLDV`, `esSDP`, `QR_con_GS`, `QR_con_HH`, `calculaQR`, `metpot2k`, `diagRH`, `svd_reducida`, `cargarDataset`, `calculaCholesky`, `pinvEcuacionesNormales`, `pinvSVD`, `pinvGramSchmidt`, `pinvHouseHolder`.
- `re-notebook-grupoTripleCYS.ipynb`: notebook con la evaluación y benchmarking de los tres métodos (Cholesky, SVD, QR con Gram-Schmidt y Householder), incluyendo las matrices de confusión, la tabla comparativa de accuracy y la síntesis final.

## Requisitos y notas de implementación

- No está permitido utilizar las funciones de `numpy` ya marcadas como prohibidas en los laboratorios; las funciones del módulo deben reemplazar dichas funcionalidades.
- El código debe estar correctamente comentado. Cada función definida debe contener un encabezado explicando los parámetros que recibe y qué se espera que retorne.
- Los nombres de las variables deben ser explicativos.
- Las conclusiones y razonamientos deben estar debidamente explicados en bloques de texto de las notebooks (celdas markdown), separados de los bloques de código, pudiendo usar LaTeX para incluir fórmulas.



# English Version
# Practical Assignment: Linear Neural Network

**Computational Linear Algebra — 2nd Semester 2025**
**Universidad de Buenos Aires — Facultad de Ciencias Exactas y Naturales**

## Introduction and Objectives

The group must apply the techniques from the Computational Linear Algebra course and the `alc.py` module (here implemented as `realc.py`) built during the lab sessions to solve this Practical Assignment's requirements.

## Learning of the Linear Neural Network

In this Practical Assignment, the weights of matrix `W` will be fitted using the methods covered in the course. The chosen method will rely on Least Squares and the computation of the Pseudo-Inverse.

Starting from the Frobenius norm $\|M\|_F^2$ of a matrix $M \in \mathbb{R}^{p \times q}$ such that:

$$
\|M\|_F^2 = \|(m_{ij})\|_F^2 = \sum_{i=1}^{p}\sum_{j=1}^{q} m_{ij}^2
$$

Then, the equation for $E(W)$ can be expressed as:

$$
E(W) = \frac{1}{p}\|Y - WX\|_F^2
$$

From this formulation, a learning rule based on the use of the Moore-Penrose pseudo-inverse can be written as:

$$
W = Y X^+
$$

where $X^+$ is the pseudo-inverse of $X$. This choice for $W$ minimizes the mean squared error.

## Transfer Learning

In this assignment, a set of images is used as input to the classification system. The goal is to identify the content of each image in this dataset. Since, in practice, converting the visual content of an image is an entire specialty of image processing and machine learning in itself, a shortcut is taken here by using Transfer Learning to "convert" an image into a feature vector.

Transfer Learning is one of the most powerful and widely used techniques in the field of Deep Learning. Instead of training a neural network from scratch, which would require an enormous amount of data and computational resources, we leverage the "knowledge" acquired by a model that has already been trained on a large-scale dataset (such as ImageNet).

In this assignment, a state-of-the-art pre-trained model, EfficientNet, is used to solve an image classification problem with a smaller dataset. The goal is to understand how to adapt the final classification layer for a new task, training only a minimal fraction of the model's parameters.

### Image dataset

The dataset consists of photographs categorized into 2 classes: dogs and cats. The full set contains 3,000 training images and 2,000 test/validation images.

The body of the EfficientNet-b3 model can be represented as a nonlinear function $b$ such that, given an input image $I_i$, it produces an output embedding $\mathbf{x}_i$:

$$
b(I_i) = \mathbf{x}_i, \; \forall I_i \in \mathcal{H}, \; \mathbf{x}_i \in \mathbb{R}^{1536}
$$

Each image $I_i$ has an associated class corresponding to the animal, forming a tuple $(I_i, t)$ with $t \in \{0, 1\}$. Adding the animal's class to the image and to the embedding as a superscript, we get:

$$
b(I_i^t) = \mathbf{x}_i^t, \; \forall I_i^t \in \mathcal{H}, \; \mathbf{x}_i^t \in \mathbb{R}^{1536}, \; t \in \{0, 1\}
$$

The transfer learning (or fine-tuning) task consists of replacing the fully connected `head` layer $W$ with a new matrix $W_{ft}$ such that:

$$
W_{ft}\,\mathbf{x}_i^t = \mathbf{e}_t
$$

where $\mathbf{e}_t$ is a canonical vector with all values equal to zero, except at index $t$, which has value 1.

## Solving the Output Dense Layer

Three algorithm options are presented for computing the weights of the last dense layer in matrix $W$. The algorithms are based on computing the Pseudo-Inverse of the embeddings matrix, but using different matrix decompositions.

### Algorithm 1 — Linear Fully Connected with Full-Rank Cholesky

**Require:** Given $X \in \mathbb{R}^{n \times p}$ and $Y \in \mathbb{R}^{m \times p}$
**Ensure:** Solution $W$ of the problem $\min_W \|Y - WX\|_2$

1. a- If $\text{rank}(X) = p$ and $n > p$, then $X^+ = (X^TX)^{-1}X^T$.
2. b- If $\text{rank}(X) = n$ and $n < p$, then $X^+ = X^T(XX^T)^{-1}$.
3. c- If $\text{rank}(X) = n$ and $n = p$, then $X^+ = X^{-1}$.
4. Compute $W = YX^+$:
   - for (a), solve the system $(X^TX)U = X^T$ by applying Cholesky to $(X^TX)$. Then solve for $W$ from $W = YU$.
   - for (b), solve the system $V(XX^T) = X^T$ by applying Cholesky to $(XX^T)$. Then solve for $W$ from $W = YV$.
   - for (c), solve for $W$ from $WX = Y$.

### Algorithm 2 — Linear Fully Connected with Singular Value Decomposition

**Require:** Given $X \in \mathbb{R}^{n \times p}$ with $n < p$, $\text{rank}(X) = n$ (full rank) and $Y \in \mathbb{R}^{m \times p}$
**Ensure:** Solution of the problem $\min_W \|Y - WX\|_2$

1. Compute the Singular Value Decomposition of $X$ such that $X = U\Sigma V^T$ where $U \in \mathbb{R}^{n \times n}$ and $V \in \mathbb{R}^{p \times p}$ are orthogonal and

$$
\Sigma = \begin{bmatrix}\Sigma_1 & 0\end{bmatrix}, \qquad
\Sigma_1 = \begin{bmatrix}
\sigma_1 & 0 & \dots & 0\\
0 & \sigma_2 & \dots & 0\\
\vdots & & \ddots & \\
0 & 0 & \dots & \sigma_n
\end{bmatrix} \in \mathbb{R}^{n \times n}
$$

2. Compute $X^+ = V\Sigma^+U^T$ where $\Sigma^+ = \begin{bmatrix}\Sigma_1^{-1}\\0\end{bmatrix}$

3. Compute the solution given by $W = YV\Sigma^+U^T$ as follows:
   - Partition matrices $U$ and $V$ into columns: $U = [U_1\;U_2]$ and $V = [V_1\;V_2]$.
   - Compute the product $V\Sigma^+ = \begin{bmatrix}V_1 & V_2\end{bmatrix}\begin{bmatrix}\Sigma_1^{-1}\\0\end{bmatrix} = \begin{bmatrix}V_1\Sigma_1^{-1} + 0\end{bmatrix}$
   - Finally $V\Sigma^+U^T = \begin{bmatrix}V_1\Sigma_1^{-1}\end{bmatrix}\begin{bmatrix}U_1^T\end{bmatrix} = \begin{bmatrix}V_1\Sigma_1^{-1}U_1^T\end{bmatrix}$ to find $W$

### Algorithm 3 — Linear Fully Connected with QR Decomposition

**Require:** Given $X \in \mathbb{R}^{n \times p}$ and $Y \in \mathbb{R}^{m \times p}$
**Ensure:** Solution of the problem $\min_W \|Y - WX\|_2$

1. We will solve the right-hand solution $X^+ = X^T(XX^T)^{-1}$.
2. Since $X \in \mathbb{R}^{n \times p}$ with $n < p$, $\text{rank}(X) = n$ (full rank), we compute QR on $X^T$: $X^T = QR$ using Householder (or Gram-Schmidt).
3. Substitute in $X^+$: $X^+ = (QR)^{-}\left((R^TQ^T)(QR)\right)^{-1} = Q\left(R^T\right)^{-1}$
4. We multiply both sides on the right by $R^T$: $X^+R^T = Q$.
5. We call $V = X^+$ and solve for $V$ in $VR^T = Q$.
6. We obtain $W = YV$.

## Assignment Description

The assignment requires using the functions developed during the lab course and consolidated in the `alc.py` module. These functions are meant to replace Python's `numpy` library, whose functions already flagged in the labs are not allowed to be used.

The materials used for the assignment are the following:

- `dataset-cats-dogs.zip`: This is the dataset of the already computed embeddings for the training (train) and validation (val) datasets using the EfficientNet model.

### 1. Data loading

a. Implement the function `cargarDataset(carpeta)` which returns the following matrices $X_t, Y_t, X_v, Y_v$. The matrices $(X_t, Y_t)$ correspond to the training examples containing the embeddings of cats and dogs together. Each column of the matrix corresponds to one embedding. Matrix $Y_t$ must be generated from reading the training files. Each column of $Y_t$ has 2 elements valued 0 or 1 depending on the class the embedding belongs to. For example, a $y_i$ for a cat should be $y_i = [1, 0]^T$, and for a dog: $y_j = [0, 1]^T$.

### 2. Normal Equations

a. Implement algorithm 1, which computes the weights $W$ using the normal equations to solve the pseudo-inverse. The function is called `pinvEcuacionesNormales(X, L, Y)`. The function receives $X$, the embeddings matrix, $L$ the Cholesky matrix, and $Y$ the training targets matrix. The function returns $W$. The Cholesky function that computes $L$ must be the group's own implementation.

### 3. Singular Value Decomposition

a. Implement algorithm 2, which obtains the weights $W$ using Singular Value Decomposition to solve the pseudo-inverse. The function to compute $U, S, V$ must be the group's own implementation. The function is called `pinvSVD(U, S, V, Y)`. The function receives matrices $U, S, V$ from the SVD decomposition, and $Y$ the training targets matrix. The function returns $W$.

### 4. QR Decomposition

Implement algorithm 3, which computes the weights $W$ through the QR decomposition.

a. **HouseHolder**: the function is called `pinvHouseHolder(Q, R, Y)`. The function receives matrices $Q, R$ from the QR decomposition using HouseHolder, and $Y$ the training targets matrix. The function returns $W$.

b. **Gram-Schmidt**: the function is called `pinvGramSchmidt(Q, R, Y)`. The function receives matrices $Q, R$ from the QR decomposition using classical Gram-Schmidt, and $Y$ the training targets matrix. The function returns $W$.

### 5. Moore-Penrose Pseudo-Inverse

a. Implement the function `esPseudoInversa(X, pX, tol=1e-8)`, which receives two matrices and returns `True` if they satisfy the Moore-Penrose conditions. Otherwise, return `False`.

### 6. Evaluation and Benchmarking

a. For each method of solving $W$ from the previous items, generate a confusion matrix evaluated from the validation/testing embedding pairs $(X_v, Y_v)$.

b. Present a comparative table of the results of each methodology, with columns showing classification performance.

### 7. Final Synthesis

Having obtained the results tables, analyze the performance of each methodology and the possible differences found. The text should be around 400 words.

## Repository Structure

- `realc.py`: module with the linear algebra functions implemented by the group (equivalent to `alc.py`), including among others: `producto_matriz_vector`, `producto_matricial`, `traspuesta`, `calculaLU`, `inversa`, `calculaLDV`, `esSDP`, `QR_con_GS`, `QR_con_HH`, `calculaQR`, `metpot2k`, `diagRH`, `svd_reducida`, `cargarDataset`, `calculaCholesky`, `pinvEcuacionesNormales`, `pinvSVD`, `pinvGramSchmidt`, `pinvHouseHolder`.
- `re-notebook-grupoTripleCYS.ipynb`: notebook with the evaluation and benchmarking of the three methods (Cholesky, SVD, QR with Gram-Schmidt and Householder), including the confusion matrices, the comparative accuracy table, and the final synthesis.

## Requirements and implementation notes

- It is not allowed to use `numpy` functions already flagged as prohibited in the labs; the module's functions must replace that functionality.
- The code must be properly commented. Each defined function must include a header explaining the parameters it receives and what it is expected to return.
- Variable names must be descriptive.
- Conclusions and reasoning must be properly explained in text blocks in the notebooks (markdown cells), separate from the code blocks, and LaTeX may be used to include formulas.
