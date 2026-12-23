import sys,os,time; sys.path.insert(0,os.path.expanduser('~/three_balls')); import compare_arms as c
for lab,bus in zip(('LEADER','FOLLOWER'),c.make_buses()):
    print('==',lab,bus.port)
    try: bus.connect(handshake=False)
    except Exception as e: print('open failed',repr(e)); continue
    try:
        alive=[]
        for n in c.JOINTS:
            m=None
            for t in range(4):
                try: m=bus.ping(n)
                except Exception as e: m=repr(e)
                if isinstance(m,int): break
                time.sleep(.05)
            print(n,'ping',m,'try',t+1); alive+=[n]*isinstance(m,int)
        for reg in ('Torque_Enable','Present_Position','Goal_Position','Present_Voltage','Present_Temperature','Present_Load','Present_Current','Status','Moving','Homing_Offset','Min_Position_Limit','Max_Position_Limit'):
            o={}
            for n in alive:
                try: o[n]=bus.read(reg,n,normalize=False,num_retry=3)
                except Exception as e: o[n]=repr(e)[:90]
            print(reg,o)
        if len(alive)==6:
            cal=bus.read_calibration(); print('calibration match',all((cal[n].homing_offset,cal[n].range_min,cal[n].range_max)==(bus.calibration[n].homing_offset,bus.calibration[n].range_min,bus.calibration[n].range_max) for n in c.JOINTS))
            P=[]; bad=0
            for _ in range(60):
                try: P.append(list(bus.sync_read('Present_Position').values()))
                except Exception: bad+=1
                time.sleep(.03)
            import numpy as np; P=np.array(P); print('pose',np.median(P,0).round(1),'range over 2 s',np.ptp(P,axis=0).round(2),'failed reads',bad,'/60')
    except Exception as e: print('ERR',repr(e))
    finally: bus.disconnect(disable_torque=False)
