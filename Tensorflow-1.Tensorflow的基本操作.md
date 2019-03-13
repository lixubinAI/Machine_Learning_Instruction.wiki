# （一）Tensorflow的基本操作

 *李旭宾 2019.3.13 20:53*
  
 
[TOC]
## 0.基础
```
    import tensorflow as tf
```
## 1.变量
### 1.1变量声明
```
    # Create a variable.
    w = tf.Variable([[0.5,1.0]])
    x = tf.Variable([[2.0],[1.0]]) 
    y = tf.matmul(w, x) 
```
> 变量声明之后并无法立即使用，此时 print(w) 报错
### 1.2变量使用

```
    #variables have to be explicitly initialized    before you can run Ops
    init_op = tf.global_variables_initializer()
    with tf.Session() as sess:
        sess.run(init_op)
        print (y.eval())
    
```
> 只有在session中进行操作，才会有值返回。session给tf的运算提供资源
## 2.占位符
### 2.1 占位符的使用（Placeholder）
> Placeholders are just holding the position for data/variable to be fed into the graph through the feed_dict argument in the session.


```
input1 = tf.placeholder(tf.float32)
input2 = tf.placeholder(tf.float32)
output = tf.mul(input1, input2)
with tf.Session() as sess:
    print(sess.run([output], feed_dict={input1:[7.], input2:[2.]}))
```
## 3.基本操作
### 3.1 创建tensor
```
# 创建 0 tensor
tf.zeros([3, 4], int32) ==> [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

# 'tensor' is [[1, 2, 3], [4, 5, 6]]
# 创建 与给定tensor 相似的 0 tensor
tf.zeros_like(tensor) ==> [[0, 0, 0], [0, 0, 0]]
# 创建 1 tensor
tf.ones([2, 3], int32) ==> [[1, 1, 1 ], [1, 1, 1]]

# 'tensor' is [[1, 2, 3], [4, 5, 6]]
# 创建 与给定tensor 相似的 1 tensor
tf.ones_like(tensor) ==> [[1, 1, 1], [1, 1, 1]]

# Constant 1-D Tensor populated with value list.

# 创建与给定 list 一致的tensor
tensor = tf.constant([1, 2, 3, 4, 5, 6, 7]) => [1 2 3 4 5 6 7]

# Constant 2-D tensor populated with scalar value -1.

# 创建符合给定 值，形状 的tensor
tensor = tf.constant(-1.0, shape=[2, 3]) => [[-1. -1. -1.]
                                              [-1. -1. -1.]]

# 创建符合给定  起始值，终值，数量 的 tensor 闭区间
tf.linspace(10.0, 12.0, 3, name="linspace") => [ 10.0  11.0  12.0]

# 'start' is 3  'limit' is 18  'delta' is 3
# 创建符合给定  起始值，终值，步长 的 tensor 左闭右开区间
tf.range(start, limit, delta) ==> [3, 6, 9, 12, 15]

# 创建服从N(-1，4）的 2X3 tensor
norm = tf.random_normal([2, 3], mean=-1, stddev=4)

# shuffle 洗牌 tensor 重置
c = tf.constant([[1, 2], [3, 4], [5, 6]])
shuff = tf.random_shuffle(c)

```
> 注意：即使使用 tf.zeros([2,3])等方法创建了tensor,作为variable使用之前还是需要进行 tf.Variable(tf.zeros([2,3]))操作

> ！！！tf.Variable 的操作实质上是一个将输入 tensor 转变为 variable的操作！！！

### 3.2 变量赋值

> state = tf.Variable(0) \
> update = tf.assign(state, new_value) \
> 变量赋值通过 tf.assign(变量名,新值)来实现

```
state = tf.Variable(0)
new_value = tf.add(state, tf.constant(1))
# 赋值
update = tf.assign(state, new_value)

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    print(sess.run(state))    
    for _ in range(3):
        sess.run(update)
        print(sess.run(state))
```

### 3.3 变量初始化 （Initialize  variables）
```
...
sess.run(tf.global_variables_initializer())
...
```
### 3.4 其他操作
```
   print(sess.run(tf.div(3,4)))   #整除 return 0
   
   print(sess.run(tf.truediv(3,4)))   #整除 return 0.75
   
   print(sess.run(tf.floordiv(3.,4.)))   #整除 return 0.
   
   print(sess.run(tf.mod(22.,5.)))   #整除 return 2.
   
   print(sess.run(tf.cross([1. ,0. ,0.],[0. ,1. ,1. ])))   #向量叉乘
   
```

### 3.5 矩阵操作
#### 3.5.1 矩阵声明 
```
  # 产生主对角线为指定张量的方阵
  tf.diag([1.0 , 1.0 ,1.0])
  
  [[1.0 , 0. ,0.0]
   ,[0.0 , 1.0 ,0.0]
   ,[0.0 , 0.0 ,1.0]
  ]
  
  # 产生服从正态分布的指定维度张量
  tf.truncated_normal([2,3])
  
  # 产生元素为定值的指定维度张量
  tf.fill([2,3],5.)
  
  tf.conver_to_tensor(np.array([[1.,2.,3.],[1.,2.,3.]]))
```
#### 3.5.2 矩阵的其他函数
> tf.transpose()  //矩阵转置

> tf.matrix_inverse()  //矩阵求逆

> tf.cholesky()  //Cholesky 分解

> tf.self_adjoin_eig()  //求特征值与特征向量


### 3.7 模型保存

> tf.train.Saver
```
#tf.train.Saver
w = tf.Variable([[0.5,1.0]])
x = tf.Variable([[2.0],[1.0]])
y = tf.matmul(w, x)
init_op = tf.global_variables_initializer()
saver = tf.train.Saver()
with tf.Session() as sess:
    sess.run(init_op)
# Do some work with the model.
# Save the variables to disk.
    save_path = saver.save(sess, "C://tensorflow//model//test")
    print ("Model saved in file: ", save_path)

```

## 4.关于Tensorflow的思考
> 与传统的编程语言、框架相比，tf试图构建的是一个完整的操作序列。tensor是其中处理的对象，而操作集合即流，tensorflow张量在预定义好的操作序列中进行流动（传递），tensorflow 因此得名。 （笔者）

## 5. General flow of Tensorflow  algorithms

1.Import datasets

2.Transform and normalize data

3.Pratition datases into train ,test ,and validation sets

4.Set hyperparameters

5.Initialize variables and placeholders   

6.Define the model structure

7.Define the loss function

8.Initialize and train the model

9.Evaluate the model

10.Tune hyperparameters

11.Deploy/predict new outcomes

