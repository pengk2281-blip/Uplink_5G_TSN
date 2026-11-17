// Event-timed cart and inverted-pendulum replay. Invoked by the Python adapter.
// Plant and controller definitions follow DETERMINISTIC6G/InvertedPendulumSimulator
// (University of Stuttgart, MIT), commit 41ca7255f25fa86f8124378633f071fad5c94060.
'use strict';
const fs = require('fs');

const mass = 0.2, cartMass = 0.5, length = 0.3, inertia = 0.006, gravity = 9.8067;
const j = inertia + mass * length * length, totalMass = cartMass + mass;
const ml2 = mass * length * length, massRatio = ml2 / j;
const lqrGain = [-3.162277660168483, -6.105688949485788, 49.16351188321586, 7.204143097154165];

function acceleration(angle, velocity, force, result) {
    const s = Math.sin(angle), c = Math.cos(angle);
    const v2 = velocity * velocity;
    result[0] = (-mass * length * s * v2 + mass * gravity * massRatio * s * c + force)
        / (totalMass - mass * massRatio * c * c);
    result[1] = (-ml2 * s * c * v2 + totalMass * gravity * length * s + length * c * force)
        / (j * (totalMass / mass) - ml2 * c * c);
}

class Cart {
    constructor(side, initialError) {
        this.x = side / 2 + initialError;
        this.v = this.theta = this.w = this.force = this.maxAngle = 0;
        this.a = new Float64Array(2);
    }

    step(h) {
        const f = this.force, t = this.theta, w = this.w, a = this.a;
        acceleration(t, w, f, a);
        const x1 = a[0], y1 = a[1];
        acceleration(t + h * w / 2, w + h * y1 / 2, f, a);
        const x2 = a[0], y2 = a[1];
        acceleration(t + h * (w + h * y1 / 2) / 2, w + h * y2 / 2, f, a);
        const x3 = a[0], y3 = a[1];
        acceleration(t + h * (w + h * y2 / 2), w + h * y3, f, a);
        this.x += h * this.v + h * h * (x1 + x2 + x3) / 6;
        this.theta += h * w + h * h * (y1 + y2 + y3) / 6;
        this.v += h * (x1 + 2 * x2 + 2 * x3 + a[0]) / 6;
        this.w += h * (y1 + 2 * y2 + 2 * y3 + a[1]) / 6;
        this.maxAngle = Math.max(this.maxAngle, Math.abs(this.theta));
    }
}

class Regulator {
    constructor(isPID, side, omega) {
        this.isPID = isPID;
        this.side = side;
        this.omega = omega;
        this.previousNs = this.lastPositionError = this.lastAngleError = 0;
    }

    compute(snapshot, i, sampledNs) {
        const x = snapshot[4*i], v = snapshot[4*i+1];
        const theta = snapshot[4*i+2], w = snapshot[4*i+3];
        const target = 10 * Math.sin(this.omega * sampledNs * 1e-9) + this.side / 2;
        const positionError = x - target;
        if (!this.isPID) {
            const k = lqrGain;
            return -(k[0] * positionError + k[1] * v + k[2] * theta + k[3] * w);
        }
        const dt = (sampledNs - this.previousNs) * 1e-9;
        const xDerivative = dt > 0 ? (positionError - this.lastPositionError) / dt : 0;
        const speedTarget = Math.max(-2.5, Math.min(2.5, -(positionError + 0.1*xDerivative)));
        const angleTarget = Math.max(-0.349, Math.min(0.349, 0.06*(v - speedTarget)));
        const angleError = theta - angleTarget;
        const angleDerivative = dt > 0 ? (angleError - this.lastAngleError) / dt : 0;
        this.previousNs = sampledNs;
        this.lastPositionError = positionError;
        this.lastAngleError = angleError;
        return -(10*angleError + angleDerivative);
    }
}

function orderByClock(clock, horizon) {
    const order = [];
    let previous = -1, sorted = true;
    for (let i = 0; i < clock.length; i++) {
        const t = clock[i];
        if (t >= 0 && t <= horizon) {
            order.push(i);
            if (t < previous) sorted = false;
            previous = t;
        }
    }
    if (!sorted) order.sort((a,b) => clock[a] - clock[b] || a - b);
    return order;
}

function clockAt(clock, order, cursor) {
    return cursor < order.length ? clock[order[cursor]] : Infinity;
}

function replay(clocks, side, omega, initialError, isPID, dropLate, horizon, cadence, maxStep, deadline, out) {
    const [birth, uplink, ready, downlink] = clocks, n = birth.length;
    const orders = clocks.map((c) => orderByClock(c, horizon));
    const sampled = new Float64Array(4*n);
    const accepted = new Uint8Array(n), validCommand = new Uint8Array(n), commands = new Float64Array(n);
    const cart = new Cart(side, initialError), reg = new Regulator(isPID, side, omega);
    // sampled, UL received, UL late, discarded by deadline, UL old, accepted,
    // computed, completed after newer computation, applied, old on arrival.
    const count = new Uint32Array(10);
    let lastUL = -1, lastReady = -1, lastDL = -1;
    let iBirth = 0, iUL = 0, iReady = 0, iDL = 0, record = 0, now = 0, tipTime = -1;
    const nRecords = Math.floor(horizon/cadence) + 1;
    out.fill(NaN, 0, nRecords);
    while (true) {
        const nextTime = Math.min(horizon, clockAt(birth, orders[0], iBirth),
            clockAt(uplink, orders[1], iUL), clockAt(ready, orders[2], iReady),
            clockAt(downlink, orders[3], iDL), record < nRecords ? record*cadence : Infinity);
        while (now < nextTime) {
            const h = Math.min(maxStep, nextTime - now);
            cart.step(h * 1e-9);
            now += h;
            if (!Number.isFinite(cart.x) || !(Math.abs(cart.theta) < Math.PI/2)) {
                tipTime = now;
                break;
            }
        }
        if (tipTime !== -1) break;
        // Instantaneous tie convention: sampling, uplink acceptance, command
        // preparation, actuation, observer. Force steps cannot jump position.
        while (clockAt(birth, orders[0], iBirth) === now) {
            const i = orders[0][iBirth++];
            sampled[4*i] = cart.x;
            sampled[4*i+1] = cart.v;
            sampled[4*i+2] = cart.theta;
            sampled[4*i+3] = cart.w;
            count[0]++;
        }
        while (clockAt(uplink, orders[1], iUL) === now) {
            const i = orders[1][iUL++];
            count[1]++;
            const late = now - birth[i] > deadline;
            if (late) count[2]++;
            if (dropLate && late) count[3]++;
            else if (i <= lastUL) count[4]++;
            else {
                accepted[i] = 1;
                lastUL = i;
                count[5]++;
            }
        }
        while (clockAt(ready, orders[2], iReady) === now) {
            const i = orders[2][iReady++];
            if (!accepted[i]) continue;
            if (i <= lastReady) { count[7]++; continue; }
            commands[i] = reg.compute(sampled, i, birth[i]);
            validCommand[i] = 1;
            lastReady = i;
            count[6]++;
        }
        while (clockAt(downlink, orders[3], iDL) === now) {
            const i = orders[3][iDL++];
            if (!validCommand[i]) continue;
            if (i <= lastDL) { count[9]++; continue; }
            cart.force = commands[i];
            lastDL = i;
            count[8]++;
        }
        if (record < nRecords && record*cadence === now) out[record++] = cart.x;
        if (now === horizon) break;
    }
    out[nRecords] = cart.maxAngle;
    out[nRecords+1] = tipTime;
    out.set(count, nRecords+2);
}

const raw = fs.readFileSync(0);
const input = new Float64Array(raw.buffer, raw.byteOffset, raw.length/8);
const [rows, samples, isPID, dropLate, horizon, cadence, maxStep, deadline] = input.subarray(0,8);
const resultWidth = Math.floor(horizon/cadence) + 1 + 12;
const result = new Float64Array(rows*resultWidth);
let p = 8;
for (let j = 0; j < rows; j++) {
    const side = input[p++], omega = input[p++], initialError = input[p++];
    const clocks = [];
    for (let k = 0; k < 4; k++) {
        clocks.push(input.subarray(p, p + samples));
        p += samples;
    }
    replay(clocks, side, omega, initialError, isPID, dropLate, horizon, cadence, maxStep,
        deadline, result.subarray(j*resultWidth, (j+1)*resultWidth));
}
if (p !== input.length) throw new Error('Invalid input length');
fs.writeFileSync(1, Buffer.from(result.buffer));
