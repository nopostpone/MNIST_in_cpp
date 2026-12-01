#include "core/weight_io.h"

#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace mnist {
namespace {

namespace fs = std::filesystem;
struct CloseFile {
    void operator()(std::FILE* file) const noexcept { std::fclose(file); }
};
using File = std::unique_ptr<std::FILE, CloseFile>;

class TemporaryFile {
public:
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    explicit TemporaryFile(const fs::path& destination) {
        std::random_device random;
        for (int attempt = 0; attempt < 8; ++attempt) {
            auto candidate = destination;
            candidate += ".tmp-" + std::to_string(random()) + "-" + std::to_string(random());
            auto file = candidate / "output";
            if (fs::create_directory(candidate)) {
                directory_ = std::move(candidate);
                path = std::move(file);
                return;
            }
        }
        throw std::runtime_error("Cannot allocate temporary file for: " + destination.string());
    }

    ~TemporaryFile() {
        std::error_code ignored;
        fs::remove(path, ignored);
        fs::remove(directory_, ignored);
    }

    fs::path path;

private:
    fs::path directory_;
};

template<class Writer>
void write_atomically(const fs::path& destination, Writer write) {
    TemporaryFile temporary(destination);
    File file(std::fopen(temporary.path.string().c_str(), "wb"));
    if (!file || !write(file.get()))
        throw std::runtime_error("Cannot write: " + destination.string());
    if (std::fclose(file.release()) != 0)
        throw std::runtime_error("Cannot close: " + destination.string());
    fs::rename(temporary.path, destination);
}

}  // namespace

void save_weights(const std::vector<Parameter*>& params, const std::string& path) {
    for (const auto* param : params)
        if (!param->data.allFinite())
            throw std::runtime_error("Cannot save non-finite weights: " + path);

    write_atomically(path, [&](std::FILE* file) {
        const auto count = static_cast<int>(params.size());
        if (std::fwrite(&count, sizeof(count), 1, file) != 1) return false;
        for (const auto* param : params) {
            const int shape[] = {static_cast<int>(param->data.rows()),
                                 static_cast<int>(param->data.cols())};
            const auto size = static_cast<size_t>(param->data.size());
            if (std::fwrite(shape, sizeof(int), 2, file) != 2 ||
                std::fwrite(param->data.data(), sizeof(float), size, file) != size)
                return false;
        }
        return true;
    });
}

void load_weights(const std::vector<Parameter*>& params, const std::string& path) {
    File file(std::fopen(path.c_str(), "rb"));
    if (!file) throw std::runtime_error("Cannot open weights: " + path);

    int count = 0;
    if (std::fread(&count, sizeof(count), 1, file.get()) != 1 ||
        count != static_cast<int>(params.size()))
        throw std::runtime_error("Invalid parameter count in weights: " + path);

    std::vector<Eigen::MatrixXf> staged;
    staged.reserve(params.size());
    for (const auto* param : params) {
        int shape[2];
        if (std::fread(shape, sizeof(int), 2, file.get()) != 2 ||
            shape[0] != param->data.rows() || shape[1] != param->data.cols())
            throw std::runtime_error("Invalid parameter shape in weights: " + path);

        auto& matrix = staged.emplace_back(shape[0], shape[1]);
        const auto size = static_cast<size_t>(matrix.size());
        if (std::fread(matrix.data(), sizeof(float), size, file.get()) != size ||
            !matrix.allFinite())
            throw std::runtime_error("Invalid parameter data in weights: " + path);
    }
    if (std::fgetc(file.get()) != EOF || std::ferror(file.get()))
        throw std::runtime_error("Invalid end of weights: " + path);

    for (size_t i = 0; i < params.size(); ++i)
        params[i]->data.swap(staged[i]);
}

void write_text_atomically(const fs::path& path, const std::string& text) {
    write_atomically(path, [&](std::FILE* file) {
        return std::fwrite(text.data(), 1, text.size(), file) == text.size();
    });
}

}  // namespace mnist
