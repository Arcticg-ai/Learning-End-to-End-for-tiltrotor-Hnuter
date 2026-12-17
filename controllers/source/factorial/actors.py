from design import *
from structured import construct, torch, nn, DirectFeedback, spec, manifest, examples, save_actor, actor_digest
from common import matvec,quaternion_matrix
from causal_motion_features import CausalWrenchFeatures
from compose_roll_response import RollResponse
from distill_wrench_response import ActuatorGeometry
# Canonical analytic Jacobian and unrolled DLS from the original matched ablation.
class DifferentialGeometry(ActuatorGeometry):
    def jacobian(self, action):
        q, thrust = action[:, :4], action[:, 4:]
        origin, rotation, center, axes = [], [], [], []
        for i, (parent, servo) in enumerate(self.frames):
            if parent < 0:
                current = torch.eye(3, device=q.device).expand(q.shape[0], -1, -1)
                pivot = q[:, :3] * 0.
            else:
                current = rotation[parent] @ self.rotations[i]
                pivot = origin[parent] + matvec(rotation[parent], self.pos[i].expand(q.shape[0], 3))
            axes.append(matvec(current, self.axes[i].expand(q.shape[0], 3)))
            if servo >= 0:
                half = .5 * q[:, servo:servo + 1]
                local = quaternion_matrix(torch.cat((half.cos(), half.sin() * self.axes[i][None]), dim=1))
                current = current @ local
            origin.append(pivot)
            rotation.append(current)
            center.append(pivot + matvec(current, self.com[i].expand(q.shape[0], 3)))
        centers = torch.stack(center, dim=1)
        axis = torch.stack([axes[i] for i in self.servos], dim=1)
        pivot = torch.stack([origin[i] for i in self.servos], dim=1)
        center_dot = torch.linalg.cross(axis[:, :, None], centers[:, None] - pivot[:, :, None])
        center_dot = center_dot * self.descendants[None, :, :, None]
        cg_dot = (center_dot * self.mass[None, None, :, None]).sum(2) / self.mass.sum()
        cg = (centers * self.mass[None, :, None]).sum(1) / self.mass.sum()
        arm = centers[:, self.rotor_id] - cg[:, None]
        rotor_axis = matvec(torch.stack(rotation, dim=1)[:, self.rotor_id], self.rotor_direction[None])
        force = rotor_axis * thrust[..., None]
        force_dot = torch.linalg.cross(axis[:, :, None], force[:, None]) * self.descendants[None, :, self.rotor_id, None]
        arm_dot = center_dot[:, :, self.rotor_id] - cg_dot[:, :, None]
        moment_dot = (torch.linalg.cross(arm_dot, force[:, None]) + torch.linalg.cross(arm[:, None], force_dot)
                      + self.rotor_reaction[None, None, :, None] * force_dot)
        by_tilt = torch.cat((force_dot.sum(2), moment_dot.sum(2)), dim=2)
        by_thrust = torch.cat((rotor_axis, torch.linalg.cross(arm, rotor_axis)
                               + self.rotor_reaction[None, :, None] * rotor_axis), dim=2)
        return torch.cat((by_tilt, by_thrust), dim=1).transpose(1, 2)


def solve_spd(matrix, rhs):
    # The positive diagonal loading makes the six-by-six system positive definite.
    # Unroll Cholesky as scalar operations so the same calculation exports to ONNX.
    lower = []
    for i in range(6):
        row = []
        for j in range(i + 1):
            pivot = matrix[:, i, j]
            for k in range(j):
                pivot = pivot - row[k] * (lower[j][k] if j < i else row[k])
            row.append(pivot / lower[j][j] if j < i else pivot.sqrt())
        lower.append(row)
    forward = []
    for i in range(6):
        value = rhs[:, i]
        for j in range(i):
            value = value - lower[i][j] * forward[j]
        forward.append(value / lower[i][i])
    backward = {}
    for i in reversed(range(6)):
        value = forward[i]
        for j in range(i + 1, 6):
            value = value - lower[j][i] * backward[j]
        backward[i] = value / lower[i][i]
    return torch.stack([backward[i] for i in range(6)], dim=1)


class AnalyticDLS(RollResponse):
    def correction(self, signal, error, weight):
        action = torch.cat((signal[:, :4], signal[:, 4:9] * 14.), dim=1)
        jac = self.geometry.jacobian(action) * self.geometry.change_scale / self.wrench_scale[:, None]
        transpose = jac.transpose(1, 2)
        factor = jac @ transpose + .035**2 * torch.eye(6, device=action.device)
        delta = matvec(transpose, solve_spd(factor, error)) * self.geometry.change_scale
        return delta.clamp(-self.geometry.step, self.geometry.step)


class MatchedDLS(DirectFeedback):
    correction=AnalyticDLS.correction

def group(k):
    if k.startswith(('features.motion','features.feedback')):return 'outer'
    if k.startswith(('response.','roll_response.')):return 'allocation'
    return 'static'
def make(arm):
    assert arm in [1,2,3,4]
    net=construct('C',161)
    assert sha(S0)==read(S0.parent/'completion.json')['checkpoint_sha256']
    net.load_state_dict(torch.load(S0,weights_only=True,map_location='cpu')['actor'])
    if arm in [2,4]:net.features=CausalWrenchFeatures(spec,manifest['base_link_com_urdf_m'])
    if arm in [1,4]:
        net.__class__=MatchedDLS
        net.geometry.__class__=DifferentialGeometry
        del net.response,net.roll_response
    for k,p in net.named_parameters():p.requires_grad_(group(k)!='static')
    return net
def counts(net):
    return {g:sum(p.numel() for k,p in net.named_parameters() if group(k)==g and p.requires_grad) for g in ('outer','allocation','static')}
def publish(net,d):
    x=examples()
    err=save_actor(net.cpu().eval(),d,x)
    meta=read(d/'export.json')
    meta.update(params=sum(p.numel() for p in net.parameters()),trainable=counts(net),parent=sha(S0))
    write(d/'export.json',meta)
    return err
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--publish',action='store_true')
    args=ap.parse_args()
    guard();verify()
    for arm in [3,4,2,1]:
        net=make(arm)
        x=examples()[:80]
        y=net(x)
        print(arm,counts(net),y.shape,y.abs().max().item())
        if arm!=4:
            y.square().mean().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters() if p.requires_grad)
        d=(RUN/'actors'/f'G{arm}_0') if args.publish else (OUT/'test'/str(arm))
        print('export',publish(net,d))
