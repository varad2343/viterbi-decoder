// Rate-1/2, K=7 convolutional encoder, generators 171/133 (octal).
// State convention matches viterbi/codec.py: newest input bit in state[5].
// The caller appends the 6 zero tail bits; `clear` returns to state 0.
`timescale 1ns/1ps
module conv_encoder (
    input  wire       clk,
    input  wire       rst,      // synchronous, active high
    input  wire       clear,    // synchronous return to state 0 (frame start)
    input  wire       in_valid,
    input  wire       in_bit,
    output reg        out_valid,
    output reg  [1:0] out_code  // out_code[0] = c0 (G0), out_code[1] = c1 (G1)
);
    localparam [6:0] G0 = 7'o171;
    localparam [6:0] G1 = 7'o133;

    reg  [5:0] state;
    wire [6:0] sreg = {in_bit, state};

    always @(posedge clk) begin
        if (rst) begin
            state     <= 6'd0;
            out_valid <= 1'b0;
            out_code  <= 2'b00;
        end else begin
            out_valid <= in_valid;
            if (in_valid) begin
                out_code <= {^(sreg & G1), ^(sreg & G0)};
                state    <= sreg[6:1];
            end else if (clear) begin
                state <= 6'd0;
            end
        end
    end
endmodule
