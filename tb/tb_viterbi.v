// Testbench: streams hard-decision symbol pairs from a hex file into the
// decoder (with pseudo-random input bubbles) and writes each decoded frame
// as one line of '0'/'1' characters. Pass/fail is decided by the Python test,
// which compares the output file against the Python reference model.
//
// Plusargs: +IN=<file> +OUT=<file> +NSYM=<symbols> +NFRAMES=<frames> +SEED=<n>
// Stimulus word per line (hex): bit0 = c0, bit1 = c1, bit2 = last-of-frame.
`timescale 1ns/1ps
module tb_viterbi;
    localparam MAXSYM = 65536;

    reg clk = 1'b0;
    reg rst = 1'b1;
    always #5 clk = ~clk;

    reg        in_valid = 1'b0;
    reg  [1:0] in_sym   = 2'b00;
    reg        in_last  = 1'b0;
    wire       in_ready;
    wire       out_valid, out_bit, out_last;

    viterbi_decoder dut (
        .clk(clk), .rst(rst),
        .in_valid(in_valid), .in_sym(in_sym), .in_last(in_last), .in_ready(in_ready),
        .out_valid(out_valid), .out_bit(out_bit), .out_last(out_last)
    );

    reg [2:0]    stim [0:MAXSYM-1];
    reg [8*512-1:0] in_file, out_file;
    integer nsym, nframes, seed, fd, k, frames_out, bits_out, cycles;
    reg fire;

    initial begin
        if (!$value$plusargs("IN=%s", in_file))   begin $display("ERROR: +IN missing");  $finish; end
        if (!$value$plusargs("OUT=%s", out_file)) begin $display("ERROR: +OUT missing"); $finish; end
        if (!$value$plusargs("NSYM=%d", nsym))    begin $display("ERROR: +NSYM missing"); $finish; end
        if (!$value$plusargs("NFRAMES=%d", nframes)) begin $display("ERROR: +NFRAMES missing"); $finish; end
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        $readmemh(in_file, stim, 0, nsym - 1);
        fd = $fopen(out_file, "w");
        frames_out = 0;
        bits_out   = 0;

        repeat (3) @(negedge clk);
        rst = 1'b0;

        // Drive on the falling edge; in_ready only changes on the rising edge,
        // so the handshake seen here is the one the DUT samples next.
        k = 0;
        while (k < nsym) begin
            @(negedge clk);
            if (($random(seed) & 3) != 0) begin   // ~25 % idle cycles
                in_valid = 1'b1;
                in_sym   = stim[k][1:0];
                in_last  = stim[k][2];
            end else begin
                in_valid = 1'b0;
            end
            fire = in_valid & in_ready;
            @(posedge clk);
            if (fire) k = k + 1;
        end
        @(negedge clk);
        in_valid = 1'b0;
    end

    // Output capture.
    always @(posedge clk) begin
        if (!rst && out_valid) begin
            $fwrite(fd, "%0d", out_bit);
            bits_out = bits_out + 1;
            if (out_last) begin
                $fwrite(fd, "\n");
                frames_out = frames_out + 1;
                if (frames_out == nframes) begin
                    $fclose(fd);
                    $display("DONE frames=%0d bits=%0d", frames_out, bits_out);
                    $finish;
                end
            end
        end
    end

    // Watchdog.
    initial begin
        cycles = 0;
        forever begin
            @(posedge clk);
            cycles = cycles + 1;
            if (cycles > 50 * MAXSYM) begin
                $display("TIMEOUT frames=%0d", frames_out);
                $fclose(fd);
                $finish;
            end
        end
    end
endmodule
