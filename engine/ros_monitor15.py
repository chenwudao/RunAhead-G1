"""Independent ROS 2 service client and telemetry consistency test."""
import rclpy,time,sys,json,numpy as np,os
from pathlib import Path
from std_srvs.srv import Trigger
from sensor_msgs.msg import JointState
from std_msgs.msg import String
folder=Path(sys.argv[1]);rclpy.init(args=[])
node=rclpy.create_node('runahead_course_monitor')
data={'joint_states':[],'targets':[]};ev=[]
def receive(key,msg):
    t=msg.header.stamp
    data[key].append(dict(ns=t.sec*1000000000+t.nanosec,name=msg.name,q=list(msg.position),v=list(msg.velocity),recv=time.monotonic_ns()))
subs=[node.create_subscription(JointState,'/runahead/'+key,lambda m,k=key:receive(k,m),500) for key in data]
subs.append(node.create_subscription(String,'/runahead/episode',lambda m:ev.append(json.loads(m.data)),20))
client=node.create_client(Trigger,'/runahead/start')
assert client.wait_for_service(timeout_sec=100)
f=client.call_async(Trigger.Request());rclpy.spin_until_future_complete(node,f,timeout_sec=20)
assert f.done() and f.result().success
print('service',f.result().message,flush=True)
deadline=time.monotonic()+160
while time.monotonic()<deadline:
    rclpy.spin_once(node,timeout_sec=.1)
    if len(ev)>=2 and all(len(a)>=ev[-1]['frames'] for a in data.values()):break
(folder/'received.json').write_text(json.dumps(dict(events=ev,**data)))
assert len(ev)==2 and ev[0]['state']=='started' and ev[1]['state']=='ended'
cid=ev[0]['case'];d=folder/(cid+'-v15')
a=np.load(d/'trace.npz');r=json.loads((d/'result.json').read_text())
n=len(a['u']);assert ev[1]['frames']==n and ev[1]['status']==r['status']
metrics=dict(case=cid,domain=os.environ.get('ROS_DOMAIN_ID'),ros=os.environ.get('ROS_DISTRO'),frames=n,rtf=r['rtf'],status=r['status'],start_service=f.result().message)
for k,target in [('joint_states',a['q'][:,7:28]),('targets',a['u'])]:
    z=data[k];assert len(z)==n
    assert all(x['name']==z[0]['name'] and len(x['name'])==21 and x['ns']==(i+1)*20000000 for i,x in enumerate(z))
    error=float(abs(np.array([x['q'] for x in z])-target).max())
    if k=='joint_states':error=max(error,float(abs(np.array([x['v'] for x in z])-a['v'][:,6:27]).max()))
    assert error<1e-9
    metrics[k]=dict(received=len(z),error=error,hz=(n-1)*1e9/(z[-1]['recv']-z[0]['recv']))
print(json.dumps(metrics),flush=True)
(folder/'ros_check.json').write_text(json.dumps(metrics,indent=2))
node.destroy_node();rclpy.shutdown()
