import robotic as ry

from my_manip import My_KOMO_Helper


def plan_point(C, target, verbose=1):
    waypoints = My_KOMO_Helper(f"point_to_{target.name}")
    waypoints.setup_sequence(C, 1, 1e-1, 1e-1)  # significant homing bias
    waypoints.komo.addObjective([1.0], ry.FS.positionDiff, ['gripper', target.name], ry.OT.eq, [1e1], [0., 0., .01])  # 1cm above
    waypoints.komo.addObjective([1.0], ry.FS.vectorZ, ['gripper'], ry.OT.eq, [1e1], [0,0,1])  # upright
    waypoints.komo.addObjective([1.0], ry.FS.vectorX, ['gripper'], ry.OT.eq, [1e1], [1,0,0])  # aligned
    ret = waypoints.solve(verbose)
    if not ret.feasible:
        return None

    motion0 = waypoints.sub_motion(0, collision_scale=0.5)
    # motion0.no_collisions([], [f_cam_coll, f_table])
    ret = motion0.solve(verbose)
    if not ret.feasible:
        return None

    return motion0.path


def test(real=False):
    C = ry.Config()
    C.addFile("../calibration/scenes/single_right/scene_calib.yml")
    C.addFrame("l_gripper", "gripper")

    arucos = []
    for f in C.getFrames():
        ats = f.getAttributes()
        if 'aruco_id' in ats:
            arucos.append(f)

    print([f.name for f in arucos])

    bot = ry.BotOp(C, useRealRobot=real)
    bot.gripperMove(0, 0.006, 1.5)

    for f in arucos:
        key = bot.home(C)
        if key == ord("q"):
            break

        path = plan_point(C, f)

        if path is not None:
            bot.moveAutoTimed(path, 1., 1.)
            key = bot.wait(C, forTimeToEnd=False)
            if key == ord("q"):
                break

    bot.home(C)


if __name__ == "__main__":
    test()


