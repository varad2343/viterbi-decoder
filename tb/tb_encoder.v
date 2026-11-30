// Testbench for conv_encoder: feeds bits (tail included) from a hex file and
// writes the code bits of each frame as one line "c0c1c0c1...".
// Plusargs: +IN=<file> +OUT=<file> +NSYM=<bits> +SEED=<n>
// Stimulus word per line (hex): bit0 = input bit, bit1 = last-of-frame.
`timescale 1ns/1ps
module tb_encoder;
    localparam MAXSYM = 65536;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg  in_valid = 1'b0, in_bit = 1'b0, clear = 1'b0;
    wire out_valid;
    wire [1:0] out_code;

    conv_encoder dut (
        .clk(clk), .rst(rst), .clear(clear),
        .in_valid(in_valid), .in_bit(in_bit),
        .out_valid(out_valid), .out_code(out_code)
    );

    reg [1:0] stim [0:MAXSYM-1];
    reg [8*512-1:0] in_file, out_file;
    integer nsym, seed, fd, k;
    reg last_d, last_q;

    initial begin
        if (!$value$plusargs("IN=%s", in_file))   begin $display("ERROR: +IN missing");  $finish; end
        if (!$value$plusargs("OUT=%s", out_file)) begin $display("ERROR: +OUT missing"); $finish; end
        if (!$value$plusargs("NSYM=%d", nsym))    begin $display("ERROR: +NSYM missing"); $finish; end
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        $readmemh(in_file, stim, 0, nsym - 1);
        fd = $fopen(out_file, "w");
        last_d = 1'b0;
        repeat (3) @(negedge clk);
        rst = 1'b0;
        k = 0;
        while (k < nsym) begin
            @(negedge clk);
            if (($random(seed) & 3) != 0) begin
                in_valid = 1'b1;
                in_bit   = stim[k][0];
                last_d   = stim[k][1];
                k = k + 1;
            end else begin
                in_valid = 1'b0;
            end
        end
        @(negedge clk);
        in_valid = 1'b0;
        repeat (3) @(negedge clk);
        $fclose(fd);
        $display("DONE");
        $finish;
    end

    // last flag delayed by one clock to line up with the registered output
    always @(posedge clk) begin
        if (rst) last_q <= 1'b0;
        else     last_q <= in_valid & last_d;
        if (!rst && out_valid) begin
            $fwrite(fd, "%0d%0d", out_code[0], out_code[1]);
            if (last_q) $fwrite(fd, "\n");
        end
    end
endmodule
