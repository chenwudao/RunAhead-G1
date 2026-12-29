"""ROS 2 Humble simulation bridge. No hardware transport."""
import os,sys,json,time
from pathlib import Path
os.environ['DEPLOY_VERSION']='15'
# The spawned planning processes also need the V15 head and short-horizon planner.
import run15
def main():
    import run15,fieldtest,rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from builtin_interfaces.msg import Time
    rclpy.init(args=[])
    node=rclpy.create_node('runahead_g1_sim')
    joint=node.create_publisher(JointState,'/runahead/joint_states',500)
    target=node.create_publisher(JointState,'/runahead/targets',500)
    event=node.create_publisher(String,'/runahead/episode',20)
    started=False
    def begin(req,res):
        nonlocal started
        res.success=not started
        res.message='start' if res.success else 'already started'
        started=True
        return res
    service=node.create_service(Trigger,'/runahead/start',begin)
    until=time.monotonic()+120
    while not started or not all(x.get_subscription_count() for x in (joint,target,event)):
        if time.monotonic()>until:raise TimeoutError('no ROS listener and start service request')
        rclpy.spin_once(node,timeout_sec=.05)
    node.destroy_service(service)
    original=fieldtest.extended
    names=None;index=0
    def publish(b,due,ticks):
        nonlocal index,names
        z=original(b,due,ticks)
        if names is None:names=[b.m.joint(i+1).name for i in range(21)]
        index+=1
        sec,ns=divmod(index*20000000,1000000000)
        stamp=Time(sec=sec,nanosec=ns)
        for publisher,pos,vel in ((target,b.d.ctrl,[]),(joint,b.d.qpos[7:28],b.d.qvel[6:27])):
            msg=JointState();msg.header.stamp=stamp;msg.header.frame_id='pelvis'
            msg.name=names;msg.position=list(pos);msg.velocity=list(vel)
            publisher.publish(msg)
        return z
    fieldtest.extended=publish
    folder=Path(sys.argv[1]).resolve()
    cases=json.loads((folder/'cases.json').read_text())
    assert len(cases)==1
    cid=cases[0]['id']
    event.publish(String(data=json.dumps(dict(state='started',case=cid))))
    sys.argv=[sys.argv[0],str(folder),'v15']
    fieldtest.main()
    r=json.loads((folder/(cid+'-v15')/'result.json').read_text())
    event.publish(String(data=json.dumps(dict(state='ended',case=cid,frames=index,status=r['status']))))
    for p in [joint,target,event]:p.wait_for_all_acked(rclpy.duration.Duration(seconds=5))
    node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
