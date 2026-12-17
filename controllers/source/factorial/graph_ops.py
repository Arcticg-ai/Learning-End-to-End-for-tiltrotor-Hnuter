"""GPU-resident indices to avoid host-to-device list operations during CUDA graph replay."""
from actors import *
from causal_motion_features import rotation_error
from nonlinear_split import Nonlinear
class Capturable(DifferentialGeometry):
    def forward(self, action, gravity):
        q,thrust=action[:,:4],action[:,4:]
        origin,rot,center,axes=[],[],[],[]
        zero=q[:, :1]*0.
        one=zero+1.
        for i,(parent,servo) in enumerate(self.frames):
            if parent<0:
                absolute=torch.eye(3,device=q.device).expand(q.shape[0],-1,-1)*one[:,None,:]
                p=torch.zeros((1,3),device=q.device)*one
            else:
                absolute=rot[parent]@self.rotations[i]
                p=origin[parent]+matvec(rot[parent],self.pos[i].expand(q.shape[0],3))
            axes.append(matvec(absolute,self.axes[i].expand(q.shape[0],3)))
            if servo>=0:
                axis=self.axes[i]
                angle=q[:,servo:servo+1]
                quat=torch.cat((torch.cos(.5*angle),torch.sin(.5*angle)*axis[None]),dim=1)
                absolute=absolute@quaternion_matrix(quat)
            origin.append(p);rot.append(absolute)
            center.append(p+matvec(absolute,self.com[i].expand(q.shape[0],3)))
        origins=torch.stack(origin,dim=1)
        centers=torch.stack(center,dim=1)
        rotation=torch.stack(rot,dim=1)
        total_com=(centers*self.mass[None,:,None]).sum(1)/self.mass.sum()
        rotor_center=centers[:,self.rotor_id]
        force=matvec(rotation[:,self.rotor_id],self.rotor_direction[None]*thrust[...,None])
        prop_torque=force*self.rotor_reaction[None,:,None]
        about_com=torch.linalg.cross(rotor_center-total_com[:,None],force)+prop_torque
        base_wrench=torch.cat((force.sum(1),about_com.sum(1)),dim=1)
        pivot=origins[:,self.ids,None,:]
        axis=torch.stack([axes[i] for i in self.servos],dim=1)
        rotor_load=torch.linalg.cross(rotor_center[:,None]-pivot,force[:,None])+prop_torque[:,None]
        weight=self.mass[None,:,None]*gravity[:,None,:]
        gravity_load=torch.linalg.cross(centers[:,None]-pivot,weight[:,None])
        holding=-((rotor_load*self.descendants[None,:,self.rotor_id,None]).sum(2)
                   +(gravity_load*self.descendants[None,:,:,None]).sum(2))
        return base_wrench,(holding*axis).sum(2)

class Heads(Nonlinear):
    def signals(self,x):
        u,v=x[:,7:10],x[:,10:13]
        up=torch.linalg.cross(u,v)
        inv=torch.stack((u,v,up),2)
        rel=inv@quaternion_matrix(x[:,93:97])
        w=matvec(inv,x[:,100:103])
        c=matvec(rel,self.center.expand_as(w))
        vel=matvec(inv,x[:,97:100])+torch.linalg.cross(w,c)
        errors=torch.cat((x[:,:3],vel-x[:,28:31],rotation_error(rel),w-5*x[:,31:34]),1)
        alpha=matvec(rel,x[:,77:80])
        acc=matvec(rel,x[:,74:77])+torch.linalg.cross(alpha,c)+torch.linalg.cross(w,torch.linalg.cross(w,c))
        spin=w.roll(-1,1)*w.roll(1,1)
        return up,torch.cat((acc,alpha,spin),1),errors

def fast(net):
    net.geometry.__class__=Capturable
    net.geometry.ids=torch.tensor(net.geometry.servos,device=net.geometry.unit.device)
    if isinstance(net.features,Nonlinear):net.features.__class__=Heads
    return net
