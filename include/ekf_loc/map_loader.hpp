#include <vector>
#include <string>
#include "ekf_loc/types.hpp"

namespace ekf_loc
{
    std::vector<ekf_loc::Landmark> load_landmarks(const std::string& path);
} // namespace ekf_loc
