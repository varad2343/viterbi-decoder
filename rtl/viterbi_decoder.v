// Hard-decision Viterbi decoder for the rate-1/2, K=7 (171,133) code.
//
// Architecture
//   * 64 parallel add-compare-select (ACS) units, one trellis stage per
//     accepted input symbol pair.
//   * Full-frame survivor memory: one 64-bit decision word per stage.
//   * Zero-terminated frames: traceback starts in state 0 after in_last,
//     one stage per clock, decoded bits written to an output buffer.
//   * Output phase streams the decoded bits (tail included) in order,
//     one per clock, with out_last on the final bit. No output back-pressure.
//
// Conventions (identical to viterbi/codec.py):
//   predecessors of state ns are p = {ns[4:0], d}, d in {0,1}
//   decoded bit for state ns is ns[5]
//   ACS tie rule: take d = 1 only if its candidate metric is strictly smaller
//   path metrics restart each frame at 0 (state 0) / INF (other states)
`timescale 1ns/1ps
module viterbi_decoder #(
    parameter MAXLEN = 1024,  // max stages per frame (data + 6 tail)
    parameter AW     = 10,    // log2(MAXLEN)
    parameter MW     = 16,    // path-metric width
    parameter INF    = 1024   // initial metric of states other than 0
) (
    input  wire       clk,
    input  wire       rst,       // synchronous, active high
    input  wire       in_valid,
    input  wire [1:0] in_sym,    // in_sym[0] = c0, in_sym[1] = c1 (hard bits)
    input  wire       in_last,   // marks the final (tail) symbol pair of a frame
    output wire       in_ready,
    output reg        out_valid,
    output reg        out_bit,
    output reg        out_last
);
    localparam [6:0] G0 = 7'o171;
    localparam [6:0] G1 = 7'o133;

    localparam [1:0] S_ACC = 2'd0, S_TB = 2'd1, S_OUT = 2'd2;

    reg  [1:0]       fsm;
    reg  [64*MW-1:0] pm;          // path metrics, state s at [s*MW +: MW]
    wire [64*MW-1:0] pm_next;
    wire [63:0]      dvec;        // ACS decisions for the current stage
    reg  [AW:0]      t;           // stages accepted in this frame
    reg  [AW:0]      len;         // frame length latched at in_last
    reg  [AW:0]      idx;         // traceback / output index
    reg  [5:0]       tb_state;

    reg  [63:0]      dec_mem [0:MAXLEN-1];
    reg              out_mem [0:MAXLEN-1];

    assign in_ready = (fsm == S_ACC);

    // Initial metric vector: 0 for state 0, INF elsewhere.
    function [64*MW-1:0] pm_init;
        input dummy;
        integer k;
        begin
            for (k = 0; k < 64; k = k + 1)
                pm_init[k*MW +: MW] = (k == 0) ? {MW{1'b0}} : INF[MW-1:0];
        end
    endfunction

    // ---------------------------------------------------------------- ACS
    genvar ns;
    generate
        for (ns = 0; ns < 64; ns = ns + 1) begin : acs
            localparam [5:0] P0 = (ns << 1) & 6'h3f;
            localparam [5:0] P1 = ((ns << 1) & 6'h3f) | 6'd1;
            localparam       U  = (ns >> 5) & 1;
            localparam [6:0] R0 = (U << 6) | P0;   // encoder register via d=0
            localparam [6:0] R1 = (U << 6) | P1;   // encoder register via d=1

            wire e00 = ^(R0 & G0);
            wire e01 = ^(R0 & G1);
            wire e10 = ^(R1 & G0);
            wire e11 = ^(R1 & G1);

            wire [1:0] bm0 = {1'b0, e00 ^ in_sym[0]} + {1'b0, e01 ^ in_sym[1]};
            wire [1:0] bm1 = {1'b0, e10 ^ in_sym[0]} + {1'b0, e11 ^ in_sym[1]};

            wire [MW-1:0] m0 = pm[P0*MW +: MW] + {{(MW-2){1'b0}}, bm0};
            wire [MW-1:0] m1 = pm[P1*MW +: MW] + {{(MW-2){1'b0}}, bm1};
            wire          d  = (m1 < m0);

            assign dvec[ns]               = d;
            assign pm_next[ns*MW +: MW]   = d ? m1 : m0;
        end
    endgenerate

    // ---------------------------------------------------------------- control
    wire [63:0] tb_word = dec_mem[idx];
    wire        tb_d    = tb_word[tb_state];

    always @(posedge clk) begin
        if (rst) begin
            fsm       <= S_ACC;
            pm        <= pm_init(1'b0);
            t         <= 0;
            len       <= 0;
            idx       <= 0;
            tb_state  <= 6'd0;
            out_valid <= 1'b0;
            out_bit   <= 1'b0;
            out_last  <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            case (fsm)
                S_ACC: begin
                    if (in_valid) begin
                        dec_mem[t[AW-1:0]] <= dvec;
                        pm <= pm_next;
                        t  <= t + 1'b1;
                        if (in_last) begin
                            len      <= t + 1'b1;
                            idx      <= t;
                            tb_state <= 6'd0;
                            fsm      <= S_TB;
                        end
                    end
                end
                S_TB: begin
                    out_mem[idx[AW-1:0]] <= tb_state[5];
                    tb_state <= {tb_state[4:0], tb_d};
                    if (idx == 0) begin
                        fsm <= S_OUT;
                    end else begin
                        idx <= idx - 1'b1;
                    end
                end
                S_OUT: begin
                    out_valid <= 1'b1;
                    out_bit   <= out_mem[idx[AW-1:0]];
                    if (idx == len - 1'b1) begin
                        out_last <= 1'b1;
                        fsm      <= S_ACC;
                        pm       <= pm_init(1'b0);
                        t        <= 0;
                        idx      <= 0;
                    end else begin
                        idx <= idx + 1'b1;
                    end
                end
                default: fsm <= S_ACC;
            endcase
        end
    end
endmodule
