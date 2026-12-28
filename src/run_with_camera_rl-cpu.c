#include "run_policy.h"

int main(int argc, char **argv)
{
    return run_with_camera_main(argc, argv, run_policy_main);
}
