// A small CNN block for the tests: convolution -> ReLU -> 2x2 max pooling -> dense layer.
// ReLU is stablehlo.maximum against zero; max pooling is stablehlo.reduce_window.
module @cnn_relu_pool {
  func.func public @main(%image: tensor<1x3x30x30xf32>, %conv_w: tensor<8x3x3x3xf32>, %fc_w: tensor<1568x10xf32>) -> tensor<1x10xf32> {
    %conv = stablehlo.convolution(%image, %conv_w)
      dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x3x30x30xf32>, tensor<8x3x3x3xf32>) -> tensor<1x8x28x28xf32>

    %zero = stablehlo.constant dense<0.0> : tensor<1x8x28x28xf32>
    %relu = stablehlo.maximum %conv, %zero : tensor<1x8x28x28xf32>

    %init = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %pool = "stablehlo.reduce_window"(%relu, %init) <{base_dilations = array<i64: 1, 1, 1, 1>, padding = dense<0> : tensor<4x2xi64>, window_dilations = array<i64: 1, 1, 1, 1>, window_dimensions = array<i64: 1, 1, 2, 2>, window_strides = array<i64: 1, 1, 2, 2>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = stablehlo.maximum %a, %b : tensor<f32>
      stablehlo.return %m : tensor<f32>
    }) : (tensor<1x8x28x28xf32>, tensor<f32>) -> tensor<1x8x14x14xf32>

    %flat = stablehlo.reshape %pool : (tensor<1x8x14x14xf32>) -> tensor<1x1568xf32>
    %fc = stablehlo.dot_general %flat, %fc_w, contracting_dims = [1] x [0] : (tensor<1x1568xf32>, tensor<1568x10xf32>) -> tensor<1x10xf32>
    return %fc : tensor<1x10xf32>
  }
}
