#pragma once

#include "core/module.h"
#include <filesystem>
#include <string>

namespace mnist {

// Keep the existing native int/float, column-major checkpoint format.
void save_weights(const std::vector<Parameter*>& params, const std::string& path);
void load_weights(const std::vector<Parameter*>& params, const std::string& path);

void write_text_atomically(const std::filesystem::path& path, const std::string& text);

}  // namespace mnist
