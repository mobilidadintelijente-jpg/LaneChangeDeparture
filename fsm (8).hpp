#pragma once
#include <string>
#include "types.hpp"
#include "lane_keeping.hpp"
#include "lane_change.hpp"

namespace lda {

// Automata determinista. step() solo guarda el estado de histeresis.
class Automaton {
public:
    explicit Automaton(const Params& p) : p_(p), ctl_(p), val_(p) {}

    Decision step(const Perception& in, int64_t now_ns) {
        Decision d;
        d.frame_id = in.frame_id;
        d.lane_change_asked = (in.request != Request::NONE);

        const double age_s = (now_ns - in.ts_ns) * 1e-9;
        d.fresh = (in.frame_id >= 0) && age_s <= p_.max_age_s && age_s > -0.5;

        // 1) Dato viejo o carril invalido -> DEGRADED: no se adivina (RNF-05).
        const bool implausible = in.lane.valid && p_.max_heading_error > 0.0 &&
                                 std::fabs(in.lane.heading_error) > p_.max_heading_error;
        if (!d.fresh || !in.lane.valid || implausible) {
            state_ = State::DEGRADED;
            d.state = state_;
            d.steer_rad = 0.0;
            d.lane_change_ok = false;
            ok_streak_ = 0;
            last_req_ = Request::NONE;
            avail_streak_[0] = avail_streak_[1] = 0;
            d.reason = !d.fresh ? "dato de percepcion viejo/ausente"
                     : !in.lane.valid ? "carril invalido"
                     : "carril implausible (|e_psi| = " + std::to_string(std::fabs(in.lane.heading_error) * 180.0 / kPi) + " deg)";
            d.lc_left_ok = d.lc_right_ok = false;
            d.lc_left_reason = d.lc_right_reason = d.reason;
            return d;
        }

        // 2) Riesgo de salida con histeresis.
        d.departing = LaneGeometry::is_departing(in.lane.lateral_error, in.lane.lane_width, p_);
        if (d.departing) state_ = State::CORRECTING;
        else if (state_ == State::CORRECTING &&
                 std::fabs(in.lane.lateral_error) < p_.recover_ey) state_ = State::LANE_KEEPING;
        else if (state_ == State::DEGRADED) state_ = State::LANE_KEEPING;
        d.state = state_;

        // 3) Direccion deseada.
        const bool steer_on = !p_.assist_only || state_ == State::CORRECTING;
        d.steer_rad = steer_on
            ? ctl_.compute_steering(in.lane.lateral_error, in.lane.heading_error, in.lane.curvature)
            : 0.0;

        // 4) Validacion de cambio de carril (TRUE/FALSE).
        if (d.lane_change_asked) {
            if (in.request != last_req_) { ok_streak_ = 0; last_req_ = in.request; }
            LaneChangeResult r = raw_check(in.request, in);
            // Confirmacion: el TRUE exige N cuadros distintos seguidos; el FALSE es inmediato.
            // (step() tambien corre por watchdog con el mismo cuadro: no cuenta dos veces.)
            if (in.frame_id != last_frame_) { last_frame_ = in.frame_id; ok_streak_ = r.ok ? ok_streak_ + 1 : 0; }
            else if (!r.ok) ok_streak_ = 0;
            if (r.ok && ok_streak_ < p_.lc_confirm_frames) {
                r.ok = false;
                r.reason = "confirmando TRUE (" + std::to_string(ok_streak_) + "/" + std::to_string(p_.lc_confirm_frames) + ")";
            }
            d.lane_change_ok = r.ok;
            d.reason = r.reason;
        } else {
            ok_streak_ = 0;
            last_req_ = Request::NONE;
        }

        // 5) Disponibilidad IZQUIERDA / DERECHA en cada cuadro (informativa; no depende de `request`).
        //    Misma validacion y misma confirmacion de N cuadros que una solicitud real, con racha propia por lado.
        for (int i = 0; i < 2; ++i) {
            const Request dir = (i == 0) ? Request::LEFT : Request::RIGHT;
            LaneChangeResult r = raw_check(dir, in);
            if (in.frame_id != avail_last_frame_[i]) {
                avail_last_frame_[i] = in.frame_id;
                avail_streak_[i] = r.ok ? avail_streak_[i] + 1 : 0;
            } else if (!r.ok) avail_streak_[i] = 0;
            if (r.ok && avail_streak_[i] < p_.lc_confirm_frames) {
                r.ok = false;
                r.reason = "confirmando TRUE (" + std::to_string(avail_streak_[i]) + "/" + std::to_string(p_.lc_confirm_frames) + ")";
            }
            (i == 0 ? d.lc_left_ok : d.lc_right_ok) = r.ok;
            (i == 0 ? d.lc_left_reason : d.lc_right_reason) = r.reason;
        }
        return d;
    }

private:
    LaneChangeResult raw_check(Request dir, const Perception& in) const {
        if (!in.objects_valid)
            return {false, "sin fuente de objetos: no se puede validar el carril objetivo"};
        if (in.objects_age_s > p_.max_objects_age_s)
            return {false, "objetos viejos (" + std::to_string(in.objects_age_s) + " s)"};
        return val_.can_change_lane(dir, in.lane, in.objects, in.ego_speed, in.ego_speed_valid);
    }

    Params p_;
    LaneKeepingController ctl_;
    LaneChangeValidator val_;
    State state_ = State::DEGRADED;
    Request last_req_ = Request::NONE;
    int ok_streak_ = 0;
    int64_t last_frame_ = -2;
    int avail_streak_[2] = {0, 0};
    int64_t avail_last_frame_[2] = {-2, -2};
};

}  // namespace lda
