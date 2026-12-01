#include "layers/conv2d.h"

#include <iostream>

namespace {

bool check(int padding, int stride) {
    constexpr int channels = 2, filters = 2, height = 4, width = 5;
    constexpr int kernel = 2, batch_size = 2, features = channels * height * width;
    mnist::Conv2D conv(channels, filters, kernel, stride, padding, height, width);
    auto parameters = conv.parameters();
    auto& weights = parameters[0]->data;
    auto& biases = parameters[1]->data;
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights.data()[i] = static_cast<float>(i % 7 - 3);
    biases << 1, -2;

    Eigen::MatrixXf input(features, batch_size);
    for (Eigen::Index i = 0; i < input.size(); ++i)
        input.data()[i] = static_cast<float>(i % 11 - 5);

    const int out_h = (height - kernel + 2 * padding) / stride + 1;
    const int out_w = (width - kernel + 2 * padding) / stride + 1;
    const int positions = out_h * out_w;
    Eigen::MatrixXf upstream(filters * positions, batch_size);
    for (Eigen::Index i = 0; i < upstream.size(); ++i)
        upstream.data()[i] = static_cast<float>(i % 5 - 2);

    Eigen::MatrixXf expected = Eigen::MatrixXf::Zero(filters * positions, batch_size);
    Eigen::MatrixXf dx = Eigen::MatrixXf::Zero(features, batch_size);
    Eigen::MatrixXf dw = Eigen::MatrixXf::Zero(weights.rows(), weights.cols());
    Eigen::MatrixXf db = Eigen::MatrixXf::Zero(filters, 1);

    for (int b = 0; b < batch_size; ++b) {
        for (int oc = 0; oc < filters; ++oc) {
            for (int pos = 0; pos < positions; ++pos) {
                const int out_index = oc * positions + pos;
                const float grad = upstream(out_index, b);
                expected(out_index, b) = biases(oc, 0);
                db(oc, 0) += grad;
                for (int patch = 0; patch < channels * kernel * kernel; ++patch) {
                    const int channel = patch / (kernel * kernel);
                    const int row = pos / out_w * stride + (patch / kernel) % kernel - padding;
                    const int col = pos % out_w * stride + patch % kernel - padding;
                    if (row < 0 || row >= height || col < 0 || col >= width) continue;
                    const int index = (channel * height + row) * width + col;
                    expected(out_index, b) += input(index, b) * weights(oc, patch);
                    dx(index, b) += grad * weights(oc, patch);
                    dw(oc, patch) += grad * input(index, b);
                }
            }
        }
    }

    const auto actual = conv.forward(input);
    if (actual.rows() == expected.rows() && actual.cols() == expected.cols() &&
        actual.isApprox(expected) && conv.backward(upstream).isApprox(dx) &&
        parameters[0]->grad.isApprox(dw) && parameters[1]->grad.isApprox(db)) {
        return true;
    }
    std::cerr << "Conv2D mismatch for padding=" << padding << ", stride=" << stride << '\n';
    return false;
}

}  // namespace

int main() {
    for (int padding : {0, 1})
        for (int stride : {1, 2})
            if (!check(padding, stride)) return 1;
    return 0;
}
