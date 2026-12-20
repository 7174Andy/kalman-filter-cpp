#pragma once

namespace ekf_loc {
    struct Pose 
    {
        double x {};
        double y {};
        double theta {};
    };

    struct Control 
    {
        double v {};
        double omega {};
    };

    struct Landmark
    {
        int id {};
        double x {};
        double y {};
    };

    struct Measurement
    {
        int landmark_id {};
        double range {};
        double bearing {};  
    };
}
